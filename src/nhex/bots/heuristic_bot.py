"""
nhex.bots.heuristic_bot: shared Numba heuristic evaluator + Beam Search engine
powering both `HeuristicBot` (1-ply greedy) and `SearchBot` (multi-ply beam
negamax/expectimax with fair undrawn-deck randomization).

Key design points
-----------------
* Single fast Numba evaluator `eval_state(state, root_player)` (~<1 us/eval) that
  simulates an immediate hypothetical battle on a 76-byte board copy to accurately
  value HQ damage, line-of-sight blocking, piercing rays, and surviving units.
* `BeamHeuristicBot(depth=1)` acts as `HeuristicBot` (1-ply greedy).
* `BeamHeuristicBot(depth=2..3, beam_width=...)` acts as `SearchBot`, planning
  multi-action combos within a turn (discard -> place -> battle) and opponent
  counterplay while preserving player-turn signs (`me` maximizes, `opp` minimizes).
* Fair imperfect information: before searching, both undrawn piles are shuffled
  with a local seed so lookahead never peeks at real future draws.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .. import board, defs
from ..engine import battle, rng as erng, rules
from ..tiles import (
    ATTACK_ROT,
    CAT_MODULE,
    CATEGORY,
    HAS_ENEMY_INIT,
    HAS_EXTRA_ACT,
    HAS_MEDIC,
    HAS_MOD_INIT,
    HAS_MOD_MELEE,
    HAS_MOD_RANGED,
    HAS_NET,
    HAS_QM,
    HAS_SCOPER,
    HAS_SHIELD,
    HAS_TRANSPORT,
    HP,
    INIT_MASK,
    IS_CLOWN,
    IS_HQ,
    IS_MOBILE,
    IS_RECON,
    IS_TOKEN,
    NET_ROT,
    PIERCING_ROT,
    RANGED_ROT,
    SHIELD_ROT,
    T_BATTLE,
    T_BOMB,
    T_GRENADE,
    T_MOVE,
    T_PUSH_BACK,
    T_SNIPER,
)
from .base import Bot

# --------------------------------------------------------------------------- #
# Precomputed frozen heuristic tables
# --------------------------------------------------------------------------- #
_CELL_DEGREE = np.array(
    [int((board.NEIGHBORS[c] >= 0).sum()) for c in range(defs.N_CELLS)],
    dtype=np.float32,
)
_CELL_DEGREE.setflags(write=False)


def _build_tile_static_value() -> np.ndarray:
    vals = np.zeros(defs.N_TILE_TYPES, dtype=np.float32)
    for t in range(defs.N_TILE_TYPES):
        if t == defs.T_NONE or IS_HQ[t]:
            continue
        if IS_TOKEN[t]:
            if t == T_BATTLE:
                vals[t] = 2.8
            elif t == T_BOMB:
                vals[t] = 3.5
            elif t == T_GRENADE:
                vals[t] = 3.2
            elif t == T_SNIPER:
                vals[t] = 2.6
            elif t == T_MOVE:
                vals[t] = 2.2
            elif t == T_PUSH_BACK:
                vals[t] = 2.0
            else:
                vals[t] = 2.0
            continue
        melee_sum = float(ATTACK_ROT[t, 0].sum())
        ranged_sum = float(RANGED_ROT[t, 0].sum())
        pierce_sum = float(PIERCING_ROT[t, 0].sum())
        net_sum = float(NET_ROT[t, 0].sum())
        shield_sum = float(SHIELD_ROT[t, 0].sum())
        mask = int(INIT_MASK[t])
        inits = [lvl for lvl in range(defs.MAX_INITIATIVE + 1) if (mask >> lvl) & 1]
        max_init = float(max(inits)) if inits else 0.0
        n_inits = float(len(inits)) if inits else 1.0
        hp = float(HP[t])
        mod_val = 0.0
        if CATEGORY[t] == CAT_MODULE:
            mod_val = (
                1.4 * float(HAS_MOD_MELEE[t])
                + 1.4 * float(HAS_MOD_RANGED[t])
                + 1.6 * float(HAS_MOD_INIT[t])
                + 2.0 * float(HAS_TRANSPORT[t])
                + 2.2 * float(HAS_MEDIC[t])
                + 1.2 * float(HAS_QM[t])
                + 2.2 * float(HAS_EXTRA_ACT[t])
                + 1.8 * float(HAS_ENEMY_INIT[t])
                + 1.6 * float(HAS_SCOPER[t])
                + 1.5 * float(IS_RECON[t])
            )
        vals[t] = (
            1.1 * hp
            + 0.45 * melee_sum
            + 0.85 * ranged_sum
            + 1.35 * pierce_sum
            + 1.45 * net_sum
            + 0.35 * shield_sum
            + 0.65 * float(IS_MOBILE[t])
            + 1.20 * float(IS_CLOWN[t])
            + 0.35 * max_init
            + 0.65 * (n_inits - 1.0)
            + mod_val
        )
    vals.setflags(write=False)
    return vals


_TILE_STATIC_VALUE = _build_tile_static_value()


# --------------------------------------------------------------------------- #
# Numba evaluator & fair determinization
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _randomize_both_undrawn(state, seed: int):
    """Shuffle both players' undrawn piles (hands & board stay untouched)."""
    s = np.empty(1, dtype=np.uint64)
    erng.init(s, np.uint64(seed))
    for p_idx in range(defs.N_PLAYERS):
        pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
        erng.shuffle(state, pile_off + ptr + hand_len, pile_off + defs.PILE_LEN, s)


@njit(cache=True, nogil=True)
def _effective_hq_hp(state, player: int) -> int:
    hp = rules.hq_hp(state, player)
    if hp > 0:
        return hp
    if rules._has_hq_in_hand(state, player):
        return 20
    return 0


@njit(cache=True, nogil=True)
def _hand_value(state, player: int, in_final: bool) -> float:
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
    total = 0.0
    for h in range(hand_len):
        t = int(state[pile_off + ptr + h])
        if t == T_BATTLE and in_final:
            continue  # battle token is unplayable in PHASE_FINAL
        total += float(_TILE_STATIC_VALUE[t])
    return total


@njit(cache=True, nogil=True)
def eval_state(state, root_player: int) -> float:
    """
    Fast heuristic evaluation of `state` from `root_player`'s perspective.
    Simulates an immediate hypothetical battle on a copy of the board to score
    projected HQ damage, lethal threats, and surviving unit balance.
    """
    opp = 3 - root_player

    if state[defs.META_DONE] != 0:
        w = int(state[defs.META_WINNER])
        hp_me = rules.hq_hp(state, root_player)
        hp_opp = rules.hq_hp(state, opp)
        if w == root_player:
            return 1000.0 + float(hp_me - hp_opp)
        if w == defs.WINNER_DRAW:
            return 0.0
        return -1000.0 + float(hp_me - hp_opp)

    hp_me = _effective_hq_hp(state, root_player)
    hp_opp = _effective_hq_hp(state, opp)

    # 1. Copy board & compute static positional score
    sim_cells = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    pos_score = 0.0
    board_units_me = 0
    board_units_opp = 0

    for c in range(defs.N_CELLS):
        base = defs.BOARD_OFF + c * defs.CELL_BYTES
        t = state[base + defs.COL_TYPE]
        o = state[base + defs.COL_OWNER]
        r = state[base + defs.COL_ROT]
        d = state[base + defs.COL_DMG]
        fl = state[base + defs.COL_FLAGS]
        sim_cells[c, 0] = t
        sim_cells[c, 1] = o
        sim_cells[c, 2] = r
        sim_cells[c, 3] = d
        sim_cells[c, 4] = fl

        if t == defs.T_NONE:
            continue

        sign = 1.0 if o == root_player else -1.0
        deg = float(_CELL_DEGREE[c])
        if IS_HQ[t]:
            # Corner/edge HQ has fewer adjacent hexes -> harder to surround
            pos_score += sign * (-0.35 * deg)
        else:
            rem_hp = float(int(HP[t]) - int(d))
            if rem_hp < 0.0:
                rem_hp = 0.0
            pos_score += sign * (0.45 * rem_hp + 0.12 * deg + 0.18 * float(_TILE_STATIC_VALUE[t]))
            if o == root_player:
                board_units_me += 1
            else:
                board_units_opp += 1

    # 2. Simulate one hypothetical battle right now
    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    battle.fast_battle(sim_cells, alive_buf, dummy_log, 0)

    sim_hp_me = 0
    sim_hp_opp = 0
    sim_units_me = 0
    sim_units_opp = 0
    for c in range(defs.N_CELLS):
        t = sim_cells[c, defs.COL_TYPE]
        if t == defs.T_NONE:
            continue
        o = sim_cells[c, defs.COL_OWNER]
        if IS_HQ[t]:
            rem = int(HP[t]) - int(sim_cells[c, defs.COL_DMG])
            if rem < 0:
                rem = 0
            if o == root_player:
                sim_hp_me = rem
            else:
                sim_hp_opp = rem
        else:
            rem = float(int(HP[t]) - int(sim_cells[c, defs.COL_DMG]))
            if o == root_player:
                sim_units_me += 1.0 + 0.25 * rem
            else:
                sim_units_opp += 1.0 + 0.25 * rem

    # Keep setup HQ HP intact if not placed on board yet
    if rules._has_hq_in_hand(state, root_player):
        sim_hp_me = 20
    if rules._has_hq_in_hand(state, opp):
        sim_hp_opp = 20

    # 3. Combine components
    score = 0.0
    # Realized HQ HP advantage
    score += 12.0 * float(hp_me - hp_opp)

    # Projected next-battle HQ damage & lethal threat
    dmg_to_opp = hp_opp - sim_hp_opp
    dmg_to_me = hp_me - sim_hp_me
    score += 7.5 * float(dmg_to_opp - dmg_to_me)

    if state[defs.META_PHASE] != defs.PHASE_SETUP:
        if sim_hp_opp == 0 and sim_hp_me > 0:
            score += 220.0
        elif sim_hp_me == 0 and sim_hp_opp > 0:
            score -= 220.0

    # Projected surviving unit advantage
    score += 2.6 * float(sim_units_me - sim_units_opp)

    # Static board & hand value (guides setup, discards, and tile retention)
    in_final = (state[defs.META_PHASE] == defs.PHASE_FINAL) or (state[defs.META_PHASE] == defs.PHASE_OVERTIME)
    hand_diff = _hand_value(state, root_player, in_final) - _hand_value(state, opp, in_final)
    score += pos_score + 0.45 * hand_diff

    return score


# --------------------------------------------------------------------------- #
# Numba 1-ply & multi-ply Beam Negamax Search
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _select_top_k(scores, n: int, k: int, maximize: bool, out_indices) -> int:
    """Partial selection sort returning indices of top `min(n, k)` actions."""
    m = n if n < k else k
    used = np.zeros(n, dtype=np.int8)
    for slot in range(m):
        best_idx = -1
        best_val = -1e30 if maximize else 1e30
        for i in range(n):
            if used[i]:
                continue
            v = scores[i]
            if (maximize and v > best_val) or ((not maximize) and v < best_val):
                best_val = v
                best_idx = i
        out_indices[slot] = best_idx
        used[best_idx] = 1
    return m


# Note: recursive JIT functions must NOT use cache=True on Windows (Numba ASLR crash on .nbc reload)
@njit(nogil=True)
def _beam_search_value(
    state,
    root_player: int,
    depth: int,
    beam_width: int,
) -> float:
    if depth <= 0 or state[defs.META_DONE] != 0:
        return eval_state(state, root_player)

    actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    n = rules.legal_actions(state, actions)
    if n <= 0:
        return eval_state(state, root_player)

    maximize = int(state[defs.META_PLAYER]) == root_player
    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    child = np.empty(defs.STATE_LEN, dtype=np.int8)
    one_ply_scores = np.empty(n, dtype=np.float32)

    for i in range(n):
        rules.apply_action(state, actions[i], child, alive_buf, prebattle, dummy_log)
        one_ply_scores[i] = eval_state(child, root_player)

    if depth == 1:
        best = one_ply_scores[0]
        for i in range(1, n):
            v = one_ply_scores[i]
            if (maximize and v > best) or ((not maximize) and v < best):
                best = v
        return float(best)

    top_idx = np.empty(beam_width, dtype=np.int32)
    m = _select_top_k(one_ply_scores, n, beam_width, maximize, top_idx)

    best_val = -1e30 if maximize else 1e30
    for slot in range(m):
        act_i = top_idx[slot]
        rules.apply_action(state, actions[act_i], child, alive_buf, prebattle, dummy_log)
        val = _beam_search_value(child, root_player, depth - 1, beam_width)
        if (maximize and val > best_val) or ((not maximize) and val < best_val):
            best_val = val

    return best_val


@njit(nogil=True)
def _choose_beam_action(
    state,
    depth: int,
    beam_width: int,
    seed: int,
    jitter: float,
    out_action,
) -> float:
    """
    Pick the best action for `state[META_PLAYER]` using `depth`-ply beam search
    over `eval_state`. Randomizes undrawn piles on a local copy first for fairness.
    """
    root = state.copy()
    _randomize_both_undrawn(root, seed)
    root_player = int(root[defs.META_PLAYER])

    actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    n = rules.legal_actions(root, actions)
    if n <= 0:
        return 0.0

    if n == 1:
        for k in range(defs.ACTION_LEN):
            out_action[k] = actions[0, k]
        return 0.0

    s = np.empty(1, dtype=np.uint64)
    erng.init(s, np.uint64(seed) ^ np.uint64(0xD1B54A32D192ED03))

    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    child = np.empty(defs.STATE_LEN, dtype=np.int8)

    one_ply_scores = np.empty(n, dtype=np.float32)
    for i in range(n):
        rules.apply_action(root, actions[i], child, alive_buf, prebattle, dummy_log)
        noise = 0.0
        if jitter > 0.0:
            # Uniform noise in [-jitter, +jitter] to break exact ties cleanly
            u = float(erng.next_u64(s) & np.uint64(0xFFFF)) / 65535.0
            noise = (2.0 * u - 1.0) * jitter
        one_ply_scores[i] = eval_state(child, root_player) + noise

    if depth <= 1:
        best_i = 0
        best_val = one_ply_scores[0]
        for i in range(1, n):
            if one_ply_scores[i] > best_val:
                best_val = one_ply_scores[i]
                best_i = i
        for k in range(defs.ACTION_LEN):
            out_action[k] = actions[best_i, k]
        return float(best_val)

    # Keep top `beam_width` actions PLUS always ensure ACT_TOKEN / ACT_END are considered
    top_idx = np.empty(beam_width + 4, dtype=np.int32)
    m = _select_top_k(one_ply_scores, n, beam_width, True, top_idx)

    for i in range(n):
        kind = actions[i, defs.ACT_KIND]
        if kind == defs.ACT_TOKEN or kind == defs.ACT_END:
            already = False
            for j in range(m):
                if top_idx[j] == i:
                    already = True
                    break
            if not already and m < len(top_idx):
                top_idx[m] = i
                m += 1

    best_i = top_idx[0]
    best_val = -1e30
    for slot in range(m):
        act_i = top_idx[slot]
        rules.apply_action(root, actions[act_i], child, alive_buf, prebattle, dummy_log)
        val = _beam_search_value(child, root_player, depth - 1, beam_width)
        if jitter > 0.0:
            u = float(erng.next_u64(s) & np.uint64(0xFFFF)) / 65535.0
            val += (2.0 * u - 1.0) * jitter
        if val > best_val:
            best_val = val
            best_i = act_i

    for k in range(defs.ACTION_LEN):
        out_action[k] = actions[best_i, k]
    return float(best_val)


# --------------------------------------------------------------------------- #
# Python Bot wrappers (shared implementation: depth=1 -> Heuristic, depth>=2 -> Search)
# --------------------------------------------------------------------------- #
class BeamHeuristicBot(Bot):
    """
    Unified heuristic + beam-search bot:
      * `depth=1`: fast 1-ply greedy heuristic (`HeuristicBot`)
      * `depth=2..3`: multi-ply beam search (`SearchBot`)
    """

    def __init__(
        self,
        depth: int = 1,
        beam_width: int = 10,
        jitter: float = 1e-3,
        name: str | None = None,
    ):
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.depth = int(depth)
        self.beam_width = int(beam_width)
        self.jitter = float(jitter)
        self.name = name or (
            "HeuristicBot" if depth == 1 else f"SearchBot(d={depth},b={beam_width})"
        )
        self._out = np.empty(defs.ACTION_LEN, dtype=np.int8)

    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        seed = int(rng.integers(1, 2**31 - 1))
        _choose_beam_action(state, self.depth, self.beam_width, seed, self.jitter, self._out)
        return self._out.copy()


class HeuristicBot(BeamHeuristicBot):
    """Bot 2: 1-ply greedy tactical heuristic (with hypothetical battle simulation)."""

    def __init__(self, jitter: float = 1e-3, name: str = "HeuristicBot"):
        super().__init__(depth=1, beam_width=1, jitter=jitter, name=name)


class SearchBot(BeamHeuristicBot):
    """Bot 3: multi-ply beam search over the shared Numba tactical evaluator."""

    def __init__(
        self,
        depth: int = 2,
        beam_width: int = 10,
        jitter: float = 1e-3,
        name: str | None = None,
    ):
        super().__init__(
            depth=depth,
            beam_width=beam_width,
            jitter=jitter,
            name=name or f"SearchBot(d={depth},b={beam_width})",
        )
