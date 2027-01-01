"""
nhex.tools.sandbox: Strict 35-tile-conserving Manual / Sandbox state editor
and verified Manual Draw controller for the Neuroshima Hex 3.0 GUI.

Invariant enforced by every mutation:
  For each player `p` (1 or 2), the 35 slots of `state[PILES_OFF + (p-1)*35 : +35]`
  ALWAYS form an exact permutation of that player's official 35-tile army deck
  (1 HQ + 34 army tiles), partitioned cleanly into:
    * `undrawn` (`ptr + hand_len .. 34`) : remaining draw pile
    * `hand`    (`ptr .. ptr + hand_len - 1`) : tiles currently in hand
    * `board`   (subset of `0 .. ptr - 1`) : tiles currently on the 19-hex board
    * `discard` (`0 .. ptr - 1` minus `board`) : discarded / destroyed tiles

No operation can ever conjure tiles outside a player's 35-tile army pool.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .. import defs, tiles
from ..engine import battle, rules


def _pile_bounds(state: np.ndarray, player: int) -> tuple[int, int, int]:
    """Return `(pile_off, ptr, hand_len)` for `player` (1 or 2)."""
    p_idx = int(player) - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hlen = int(state[defs.HAND_LEN_OFF + p_idx])
    return pile_off, ptr, hlen


def official_army_counts(army_id: int) -> Counter[int]:
    """Exact 35-tile multiset of an official NH 3.0 army (1 HQ + 34 deck tiles)."""
    counts: Counter[int] = Counter()
    counts[int(tiles.ARMY_HQ[army_id])] = 1
    for t in range(1, tiles.N_TYPES):
        c = int(tiles.ARMY_DECK_COUNTS[army_id, t])
        if c > 0:
            counts[t] = c
    return counts


def get_zone_counts(state: np.ndarray, player: int) -> dict[str, Counter[int]]:
    """
    Return exact tile counts per zone for `player`:
      `undrawn`, `hand`, `board`, `discard`.
    """
    pile_off, ptr, hlen = _pile_bounds(state, player)
    pile = state[pile_off: pile_off + defs.PILE_LEN]

    consumed = Counter(int(x) for x in pile[:ptr])
    hand = Counter(int(x) for x in pile[ptr: ptr + hlen])
    undrawn = Counter(int(x) for x in pile[ptr + hlen: defs.PILE_LEN])

    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    board_cnt: Counter[int] = Counter()
    for c in range(defs.N_CELLS):
        t = int(cells[c, defs.COL_TYPE])
        if t != defs.T_NONE and int(cells[c, defs.COL_OWNER]) == player:
            board_cnt[t] += 1

    discard = consumed - board_cnt
    return {
        "undrawn": undrawn,
        "hand": hand,
        "board": board_cnt,
        "discard": discard,
    }


def verify_deck_conservation(state: np.ndarray, player: int) -> bool:
    """True iff `player`'s 35-tile pile is an exact permutation of their official army."""
    aid = int(state[defs.META_ARMY_P1]) if player == defs.OWNER_P1 else int(state[defs.META_ARMY_P2])
    pile_off, ptr, hlen = _pile_bounds(state, player)
    if not (0 <= ptr <= defs.PILE_LEN and 0 <= hlen <= defs.HAND_SIZE and ptr + hlen <= defs.PILE_LEN):
        return False
    pile = state[pile_off: pile_off + defs.PILE_LEN]
    return Counter(int(x) for x in pile) == official_army_counts(aid)


def get_draw_pool_counts(state: np.ndarray, player: int, kept_count: int) -> Counter[int]:
    """
    Return exact tile counts legally available to fill the newly drawn hand slots
    (`ptr + kept_count .. 34`) for `player` (covers the auto-drawn slots + undrawn pile).
    """
    pile_off, ptr, hlen = _pile_bounds(state, player)
    kept = max(0, min(int(kept_count), hlen))
    region = state[pile_off + ptr + kept: pile_off + defs.PILE_LEN]
    return Counter(int(x) for x in region)


def sync_phase_and_stage(state: np.ndarray) -> None:
    """
    Keep `META_PHASE`, `META_STAGE`, `META_DONE` consistent after sandbox edits
    (does not touch active mid-battle / sub-stage pointers).
    """
    if int(state[defs.META_BATTLE_INIT]) >= 0:
        return
    stage = int(state[defs.META_STAGE])
    if stage in (
        defs.STAGE_SELECT_TARGET,
        defs.STAGE_MOVE_SRC,
        defs.STAGE_MOVE_DST,
        defs.STAGE_PUSH_SRC,
        defs.STAGE_PUSH_ENEMY,
        defs.STAGE_PUSH_DST,
        defs.STAGE_MEDIC_PICK,
        defs.STAGE_MEDIC_TARGET,
        defs.STAGE_QM_CHOICE,
        defs.STAGE_CLOWN_CHOICE,
    ):
        return

    hq1_on = rules.hq_cell(state, defs.OWNER_P1) >= 0
    hq2_on = rules.hq_cell(state, defs.OWNER_P2) >= 0
    _, ptr1, hl1 = _pile_bounds(state, defs.OWNER_P1)
    _, ptr2, hl2 = _pile_bounds(state, defs.OWNER_P2)
    rem1 = defs.PILE_LEN - ptr1 - hl1
    rem2 = defs.PILE_LEN - ptr2 - hl2

    if hq1_on and hq2_on:
        if int(state[defs.META_PHASE]) == defs.PHASE_SETUP:
            state[defs.META_PHASE] = defs.PHASE_PLAY
            if int(state[defs.META_TURN]) < 2:
                state[defs.META_TURN] = 2
        if int(state[defs.META_PHASE]) == defs.PHASE_PLAY and (rem1 == 0 or rem2 == 0):
            state[defs.META_PHASE] = defs.PHASE_FINAL
            state[defs.META_FINAL_LEFT] = defs.FINAL_TURNS
        elif int(state[defs.META_PHASE]) == defs.PHASE_FINAL and rem1 > 0 and rem2 > 0:
            state[defs.META_PHASE] = defs.PHASE_PLAY
            state[defs.META_FINAL_LEFT] = 0

    cur = int(state[defs.META_PLAYER])
    _, _, cur_hl = _pile_bounds(state, cur)
    if int(state[defs.META_PHASE]) == defs.PHASE_SETUP:
        state[defs.META_STAGE] = defs.STAGE_PLACE
        state[defs.META_PLACEMENTS_LEFT] = 1
    else:
        if cur_hl >= defs.HAND_SIZE and stage == defs.STAGE_PLACE:
            # Keep STAGE_DISCARD if 3 tiles are in hand and no placements used yet
            if int(state[defs.META_PLACEMENTS_LEFT]) >= defs.MAX_PLACEMENTS:
                state[defs.META_STAGE] = defs.STAGE_DISCARD
        elif cur_hl < defs.HAND_SIZE and stage in (defs.STAGE_DISCARD, defs.STAGE_MULLIGAN):
            state[defs.META_STAGE] = defs.STAGE_PLACE


def apply_manual_draw(
    state: np.ndarray,
    player: int,
    kept_count: int,
    chosen_tiles: list[int],
) -> None:
    """
    Place the exact user-selected `chosen_tiles` into `player`'s newly drawn hand
    slots (`ptr + kept_count .. ptr + hand_len - 1`), strictly verified against
    `player`'s available draw pool (`ptr + kept_count .. 34`).

    Zero tiles are ever created or destroyed; the remaining undrawn pile stays
    an exact multiset complement of the chosen tiles.
    """
    pile_off, ptr, hlen = _pile_bounds(state, player)
    kept = max(0, min(int(kept_count), hlen))
    expected_k = hlen - kept
    if len(chosen_tiles) != expected_k:
        raise ValueError(
            f"Oczekiwano dokładnie {expected_k} dobranych żetonów, wybrano {len(chosen_tiles)}."
        )

    avail = get_draw_pool_counts(state, player, kept)
    req = Counter(int(t) for t in chosen_tiles)
    for t, need in req.items():
        if avail[t] < need:
            raise ValueError(
                f"Brak wystarczającej liczby kopii '{tiles.TILE_NAMES[t]}' na kupce "
                f"(wymagane {need}, dostępne {avail[t]})."
            )

    # Swap each chosen tile from [slot .. 34] into its exact hand position
    for j, t_want in enumerate(chosen_tiles):
        slot = pile_off + ptr + kept + j
        t_want = int(t_want)
        if int(state[slot]) == t_want:
            continue
        found = -1
        for scan in range(slot + 1, pile_off + defs.PILE_LEN):
            if int(state[scan]) == t_want:
                found = scan
                break
        if found < 0:
            raise RuntimeError(f"Internal pile invariant error while placing tile {t_want}")
        state[slot], state[found] = state[found], state[slot]

    # Re-evaluate post-draw stage (handles STAGE_MULLIGAN / STAGE_DISCARD / STAGE_PLACE accurately!)
    if int(state[defs.META_PHASE]) != defs.PHASE_SETUP and int(state[defs.META_PLAYER]) == int(player):
        rules._enter_post_draw_stage(state, int(player))


def move_pile_to_hand(state: np.ndarray, player: int, tile_type: int) -> None:
    """Draw 1 specific `tile_type` from `player`'s undrawn pile into hand (max 3)."""
    pile_off, ptr, hlen = _pile_bounds(state, player)
    if hlen >= defs.HAND_SIZE:
        raise ValueError("Ręka ma już maksymalnie 3 żetony.")
    t = int(tile_type)
    unseen_start = pile_off + ptr + hlen
    found = -1
    for scan in range(unseen_start, pile_off + defs.PILE_LEN):
        if int(state[scan]) == t:
            found = scan
            break
    if found < 0:
        raise ValueError(f"Żeton '{tiles.TILE_NAMES[t]}' nie znajduje się na kupce gracza P{player}.")
    state[unseen_start], state[found] = state[found], state[unseen_start]
    state[defs.HAND_LEN_OFF + (player - 1)] = hlen + 1
    sync_phase_and_stage(state)


def move_hand_to_pile(state: np.ndarray, player: int, hand_idx: int) -> int:
    """Return `hand[hand_idx]` back to `player`'s undrawn pile. Returns removed tile_type."""
    pile_off, ptr, hlen = _pile_bounds(state, player)
    if not (0 <= hand_idx < hlen):
        raise ValueError("Nieprawidłowy indeks na ręce.")
    pos = pile_off + ptr + hand_idx
    last_pos = pile_off + ptr + hlen - 1
    t = int(state[pos])
    if pos != last_pos:
        state[pos], state[last_pos] = state[last_pos], state[pos]
    state[defs.HAND_LEN_OFF + (player - 1)] = hlen - 1
    sync_phase_and_stage(state)
    return t


def swap_hand_tile_with_pile(state: np.ndarray, player: int, hand_idx: int, new_tile_type: int) -> None:
    """Swap `hand[hand_idx]` with a specific copy of `new_tile_type` from `player`'s undrawn pile."""
    pile_off, ptr, hlen = _pile_bounds(state, player)
    if not (0 <= hand_idx < hlen):
        raise ValueError("Nieprawidłowy indeks na ręce.")
    t = int(new_tile_type)
    unseen_start = pile_off + ptr + hlen
    found = -1
    for scan in range(unseen_start, pile_off + defs.PILE_LEN):
        if int(state[scan]) == t:
            found = scan
            break
    if found < 0:
        raise ValueError(f"Żeton '{tiles.TILE_NAMES[t]}' nie znajduje się na kupce gracza P{player}.")
    pos = pile_off + ptr + hand_idx
    state[pos], state[found] = state[found], state[pos]
    if int(state[defs.META_PLAYER]) == int(player) and int(state[defs.META_PHASE]) != defs.PHASE_SETUP:
        if int(state[defs.META_STAGE]) in (defs.STAGE_MULLIGAN, defs.STAGE_DISCARD, defs.STAGE_PLACE):
            if int(state[defs.META_PLACEMENTS_LEFT]) >= defs.MAX_PLACEMENTS:
                rules._enter_post_draw_stage(state, int(player))


def move_discard_to_pile(state: np.ndarray, player: int, tile_type: int) -> None:
    """
    Put 1 copy of `tile_type` from `player`'s discarded/destroyed pool back onto
    their undrawn draw pile (`deck_left += 1`, preserving all 35 tiles and hand).
    """
    t = int(tile_type)
    zones = get_zone_counts(state, player)
    if zones["discard"][t] <= 0:
        raise ValueError(
            f"Brak wolnej kopii '{tiles.TILE_NAMES[t]}' w odrzuconych/zniszczonych gracza P{player}."
        )
    pile_off, ptr, hlen = _pile_bounds(state, player)
    pos = -1
    for scan in range(pile_off, pile_off + ptr):
        if int(state[scan]) == t:
            pos = scan
            break
    if pos < 0:
        raise RuntimeError(f"Internal pile invariant error for discard->pile tile {t}")

    # Move chosen copy to pile_off + ptr - 1, shift hand left by 1, place at pile_off + ptr - 1 + hlen
    last_cons = pile_off + ptr - 1
    if pos != last_cons:
        state[pos], state[last_cons] = state[last_cons], state[pos]
    hand_copy = state[pile_off + ptr: pile_off + ptr + hlen].copy()
    state[pile_off + ptr - 1: pile_off + ptr - 1 + hlen] = hand_copy
    state[pile_off + ptr - 1 + hlen] = t
    state[defs.PILE_PTR_OFF + (player - 1)] = ptr - 1
    sync_phase_and_stage(state)


def move_pile_to_discard(state: np.ndarray, player: int, tile_type: int) -> None:
    """
    Move 1 copy of `tile_type` from `player`'s undrawn pile into consumed/discarded
    (`deck_left -= 1`, preserving hand and all 35 tiles).
    """
    t = int(tile_type)
    pile_off, ptr, hlen = _pile_bounds(state, player)
    unseen_start = pile_off + ptr + hlen
    found = -1
    for scan in range(unseen_start, pile_off + defs.PILE_LEN):
        if int(state[scan]) == t:
            found = scan
            break
    if found < 0:
        raise ValueError(f"Żeton '{tiles.TILE_NAMES[t]}' nie znajduje się na kupce gracza P{player}.")

    if found != unseen_start:
        state[unseen_start], state[found] = state[found], state[unseen_start]
    hand_copy = state[pile_off + ptr: pile_off + ptr + hlen].copy()
    state[pile_off + ptr] = t
    state[pile_off + ptr + 1: pile_off + ptr + 1 + hlen] = hand_copy
    state[defs.PILE_PTR_OFF + (player - 1)] = ptr + 1
    sync_phase_and_stage(state)


def move_hand_to_discard(state: np.ndarray, player: int, hand_idx: int) -> int:
    """Discard `hand[hand_idx]` directly into consumed/discarded (without spending turn actions)."""
    _, _, hlen = _pile_bounds(state, player)
    if not (0 <= hand_idx < hlen):
        raise ValueError("Nieprawidłowy indeks na ręce.")
    t = int(rules._remove_from_hand(state, int(player), int(hand_idx)))
    sync_phase_and_stage(state)
    return t


def sandbox_place_on_board(
    state: np.ndarray,
    cell: int,
    player: int,
    tile_type: int,
    rot: int = 0,
    prefer_source: str = "auto",
) -> str:
    """
    Place 1 verified copy of `tile_type` belonging to `player` onto empty hex `cell`.
    Automatically pulls from `undrawn` -> `hand` -> `discard` (or specified source)
    so the 35-tile army multiset is NEVER violated.
    Returns the source zone label (`'kupka'`, `'ręka'`, or `'odrzucone'`).
    """
    if not (0 <= cell < defs.N_CELLS):
        raise ValueError("Nieprawidłowy indeks pola planszy.")
    t = int(tile_type)
    if not tiles.IS_PLACEABLE[t]:
        raise ValueError(f"Żeton '{tiles.TILE_NAMES[t]}' jest żetonem akcji — nie można położyć go na planszy.")

    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    if int(cells[cell, defs.COL_TYPE]) != defs.T_NONE:
        raise ValueError(f"Pole {cell} jest już zajęte.")
    if tiles.IS_HQ[t] and rules.hq_cell(state, int(player)) >= 0:
        raise ValueError(f"Gracz P{player} ma już swój Sztab na planszy!")

    zones = get_zone_counts(state, player)
    order = (
        ("undrawn", "hand", "discard")
        if prefer_source == "auto"
        else (prefer_source, "undrawn", "hand", "discard")
    )
    used_zone = ""
    for z in order:
        if z == "undrawn" and zones["undrawn"][t] > 0:
            move_pile_to_discard(state, player, t)
            used_zone = "kupka"
            break
        if z == "hand" and zones["hand"][t] > 0:
            pile_off, ptr, hlen = _pile_bounds(state, player)
            for hi in range(hlen):
                if int(state[pile_off + ptr + hi]) == t:
                    rules._remove_from_hand(state, int(player), hi)
                    used_zone = "ręka"
                    break
            break
        if z == "discard" and zones["discard"][t] > 0:
            # Already in consumed[0..ptr-1]; placing on board moves 1 copy from discard -> board
            used_zone = "odrzucone"
            break

    if not used_zone:
        raise ValueError(
            f"Wszystkie kopie '{tiles.TILE_NAMES[t]}' gracza P{player} są już na planszy "
            f"(lub nie należą do jego armii)!"
        )

    period = max(1, int(tiles.ROT_PERIOD[t]))
    cells[cell, defs.COL_TYPE] = t
    cells[cell, defs.COL_OWNER] = int(player)
    cells[cell, defs.COL_ROT] = int(rot) % period
    cells[cell, defs.COL_DMG] = 0
    cells[cell, defs.COL_FLAGS] = 0
    state[defs.PENDING_DMG_OFF + cell] = 0
    state[defs.META_DONE] = 0
    state[defs.META_WINNER] = 0
    sync_phase_and_stage(state)
    return used_zone


def sandbox_remove_from_board(state: np.ndarray, cell: int, return_to_pile: bool = False) -> tuple[int, int]:
    """
    Remove tile from board hex `cell`.
    If `return_to_pile=True`, returns it straight back to the owner's undrawn pile;
    otherwise leaves it in the owner's discard/graveyard pool.
    Returns `(tile_type, owner)`.
    """
    if not (0 <= cell < defs.N_CELLS):
        raise ValueError("Nieprawidłowy indeks pola planszy.")
    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    t = int(cells[cell, defs.COL_TYPE])
    if t == defs.T_NONE:
        raise ValueError(f"Pole {cell} jest już puste.")
    owner = int(cells[cell, defs.COL_OWNER])
    cells[cell, :] = 0
    state[defs.PENDING_DMG_OFF + cell] = 0
    if return_to_pile:
        move_discard_to_pile(state, owner, t)
    else:
        sync_phase_and_stage(state)
    return t, owner


def sandbox_edit_board_tile(
    state: np.ndarray,
    cell: int,
    delta_dmg: int = 0,
    delta_rot: int = 0,
) -> tuple[int, int, int]:
    """
    Adjust damage and/or rotation of tile on `cell`.
    Returns `(tile_type, new_hp_rem, new_rot)`.
    """
    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    t = int(cells[cell, defs.COL_TYPE])
    if t == defs.T_NONE:
        raise ValueError(f"Pole {cell} jest puste.")
    max_hp = max(1, int(tiles.HP[t]))
    cur_dmg = int(cells[cell, defs.COL_DMG])
    new_dmg = max(0, min(max_hp - 1, cur_dmg + int(delta_dmg)))
    cells[cell, defs.COL_DMG] = new_dmg
    period = max(1, int(tiles.ROT_PERIOD[t]))
    new_rot = (int(cells[cell, defs.COL_ROT]) + int(delta_rot)) % period
    cells[cell, defs.COL_ROT] = new_rot
    return t, max_hp - new_dmg, new_rot


def sandbox_set_active_player(state: np.ndarray, player: int) -> None:
    """Switch active player cleanly (resets sub-stage flags if not mid-battle)."""
    if int(state[defs.META_BATTLE_INIT]) >= 0:
        raise ValueError("Nie można zmienić aktywnego gracza w trakcie aktywnej bitwy.")
    p = defs.OWNER_P1 if int(player) == defs.OWNER_P1 else defs.OWNER_P2
    state[defs.META_PLAYER] = p
    state[defs.META_RETURN_PLAYER] = p
    state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE
    state[defs.META_SRC_CELL] = defs.ACT_NONE
    state[defs.META_AUX_CELL] = defs.ACT_NONE
    state[defs.META_PLACEMENTS_LEFT] = 1 if int(state[defs.META_PHASE]) == defs.PHASE_SETUP else defs.MAX_PLACEMENTS
    _, _, hl = _pile_bounds(state, p)
    if int(state[defs.META_PHASE]) == defs.PHASE_SETUP:
        state[defs.META_STAGE] = defs.STAGE_PLACE
    elif hl >= defs.HAND_SIZE:
        state[defs.META_STAGE] = defs.STAGE_DISCARD
    else:
        state[defs.META_STAGE] = defs.STAGE_PLACE


def sandbox_start_manual_battle(state: np.ndarray, prebattle_out: np.ndarray, log_out: np.ndarray) -> tuple[bool, int]:
    """Trigger an immediate standard Battle on the current board (with resumable Medic/QM/Clown!)."""
    if int(state[defs.META_BATTLE_INIT]) >= 0:
        raise ValueError("Bitwa już trwa!")
    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    prebattle_out[:, :] = cells[:, :]
    state[defs.META_RETURN_PLAYER] = state[defs.META_PLAYER]
    finished, log_end = battle.start_battle(state, defs.BREASON_TOKEN, log_out, 0)
    if finished:
        state[defs.META_BATTLE_REASON] = defs.BREASON_NONE
        state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE
        rules._check_hq_death(state)
    return bool(finished), int(log_end)
