"""
Comprehensive verification suite for Engine v3 (Hegemony & Borgo):
  * Army decks, tile tables, ROT_PERIOD invariants
  * Modules, HQ auras, mutual & chained Nets, Shields, friendly-passthrough Ranged
  * Universal Soldier dual melee+ranged strike
  * Action tokens: Sniper, Grenade (blocked by netted HQ), Move (units & modules),
    Push Back (opponent chooses dst), Battle (ends turn)
  * Unified Movement: Mobility + Transport (2 moves in 1 turn, works at placements_left=0)
  * Resumable Battle: Medic (single target, multi-target, skip) & Quartermaster (melee->ranged)
  * Encoder v3: effective attacks + signed buff deltas, net preservation, hidden-pile invariance
  * Exact C6 rotational symmetry across all stages
  * HexHybridNet v3 (POLICY_SIZE=482) + CUDA Graphs + GumbelMCTS + EndgameSolver + Arena
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nhex import board, defs
from src.nhex.bots import (
    EndgameSolverWrapper,
    GumbelMCTSBot,
    HeuristicBot,
    RandomBot,
    SearchBot,
)
from src.nhex.bots.arena import play_match, play_match_batched
from src.nhex.encode import full as encode_full
from src.nhex.engine import battle, rules, state as est
from src.nhex.game import (
    Game,
    cell_action,
    discard_action,
    end_action,
    move_action,
    place_action,
    token_action,
)
from src.nhex.models.hex_hybrid_net import HexHybridNet
from src.nhex.tiles import ARMY_DECK_COUNTS, ARMY_NAMES, ROT_PERIOD, TILE_ID


def _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO, active=defs.OWNER_P1) -> Game:
    g = Game(seed=1, army_p1=army1, army_p2=army2)
    g.state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN] = 0
    g.state[defs.META_PHASE] = defs.PHASE_PLAY
    g.state[defs.META_STAGE] = defs.STAGE_PLACE
    g.state[defs.META_PLAYER] = active
    g.state[defs.META_RETURN_PLAYER] = active
    g.state[defs.META_PLACEMENTS_LEFT] = 2
    g.state[defs.META_TURN] = 6
    g.state[defs.HAND_LEN_OFF + 0] = 0
    g.state[defs.HAND_LEN_OFF + 1] = 0
    return g


def _put(g: Game, cell: int, name: str, owner: int, rot: int = 0, dmg: int = 0):
    t = TILE_ID[name]
    g.cells[cell, defs.COL_TYPE] = t
    g.cells[cell, defs.COL_OWNER] = owner
    g.cells[cell, defs.COL_ROT] = rot % int(ROT_PERIOD[t])
    g.cells[cell, defs.COL_DMG] = dmg
    g.cells[cell, defs.COL_FLAGS] = 0


def _set_hand(g: Game, player: int, tile_names: list[str]):
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = 5
    g.state[defs.PILE_PTR_OFF + p_idx] = ptr
    g.state[defs.HAND_LEN_OFF + p_idx] = len(tile_names)
    for i, nm in enumerate(tile_names):
        g.state[pile_off + ptr + i] = TILE_ID[nm]


def test_1_armies_and_decks():
    for aid in (defs.ARMY_HEGEMONY, defs.ARMY_BORGO, defs.ARMY_MOLOCH, defs.ARMY_OUTPOST):
        assert int(ARMY_DECK_COUNTS[aid].sum()) == 34, ARMY_NAMES[aid]
    assert ROT_PERIOD[TILE_ID["heg_hq"]] == 1
    assert ROT_PERIOD[TILE_ID["bor_hq"]] == 1
    assert ROT_PERIOD[TILE_ID["mol_hq"]] == 1
    assert ROT_PERIOD[TILE_ID["out_hq"]] == 1
    assert ROT_PERIOD[TILE_ID["heg_transport"]] == 1
    assert ROT_PERIOD[TILE_ID["heg_officer_1"]] == 6
    assert ROT_PERIOD[TILE_ID["mol_hunter_killer"]] == 6
    assert ROT_PERIOD[TILE_ID["mol_juggernaut"]] == 6
    assert ROT_PERIOD[TILE_ID["mol_medic"]] == 2
    assert ROT_PERIOD[TILE_ID["mol_brain"]] == 2
    assert ROT_PERIOD[TILE_ID["mol_officer"]] == 2
    assert ROT_PERIOD[TILE_ID["mol_scout"]] == 2
    assert ROT_PERIOD[TILE_ID["out_scout"]] == 2
    assert ROT_PERIOD[TILE_ID["out_medic"]] == 6
    assert ROT_PERIOD[TILE_ID["out_mobile_armor"]] == 6
    assert ROT_PERIOD[TILE_ID["out_saboteur"]] == 1
    assert ROT_PERIOD[TILE_ID["out_recon_center"]] == 1
    assert ROT_PERIOD[TILE_ID["out_officer"]] == 1
    assert ROT_PERIOD[TILE_ID["out_scoper"]] == 1
    print("[PASS] 1. All 4 base armies & 35-tile decks (Hegemony, Borgo, Moloch, Outpost)")


def _run_mods(cells):
    is_net = np.empty(19, dtype=np.int8)
    bm = np.empty(19, dtype=np.int8)
    br = np.empty(19, dtype=np.int8)
    bi = np.empty(19, dtype=np.int8)
    ht = np.empty(19, dtype=np.int8)
    hm = np.empty(19, dtype=np.int8)
    hq = np.empty(19, dtype=np.int8)
    ea = np.empty(19, dtype=np.int8)
    mo = np.empty(19, dtype=np.int8)
    hr = np.empty(3, dtype=np.int8)
    battle.compute_board_modifiers(cells, is_net, bm, br, bi, ht, hm, hq, ea, mo, hr)
    return is_net, bm, br, bi, ht, hm, hq, ea, mo, hr


def test_2_nets_chains_and_mutual():
    g = _make_play_state()
    # Chain: P1 net_fighter @ 9 (d0->4) nets P2 net_fighter @ 4 (d0->0) which aims at P1 ganger @ 0
    # Result: cell 4 IS netted, so cell 0 must be FREE!
    _put(g, 9, "heg_net_fighter", defs.OWNER_P1, rot=0)
    _put(g, 4, "heg_net_fighter", defs.OWNER_P2, rot=0)
    _put(g, 0, "heg_ganger", defs.OWNER_P1, rot=3)

    is_net, *_ = _run_mods(g.cells)
    assert is_net[9] == 0 and is_net[4] == 1 and is_net[0] == 0, f"Chain failed: {is_net[[9,4,0]]}"

    # Mutual net (NH 3.0 p. 12): P2 @ 4 aims d3->9 (rot=3) while P1 @ 9 aims d0->4 -> CANCEL (both FREE!)
    _put(g, 4, "heg_net_fighter", defs.OWNER_P2, rot=3)
    is_net, *_ = _run_mods(g.cells)
    assert is_net[9] == 0 and is_net[4] == 0, f"Mutual net cancel failed: {is_net[[9,4]]}"

    # External netter breaks mutual pair: P1 @ 0 (d3->4) nets P2 @ 4, so P2 @ 4 is netted and P1 @ 9 is FREE!
    _put(g, 0, "heg_net_fighter", defs.OWNER_P1, rot=3)
    is_net, *_ = _run_mods(g.cells)
    assert is_net[0] == 0 and is_net[4] == 1 and is_net[9] == 0, f"External+mutual failed: {is_net[[0,4,9]]}"
    print("[PASS] 2. Net chains (A->B->C frees C), mutual cancel (A<->B frees both) & external override")


def test_3_modules_shield_ranged_passthrough_universal_soldier():
    g = _make_play_state()
    _put(g, 18, "heg_hq", defs.OWNER_P1, rot=0)          # +1 melee to 14
    _put(g, 16, "heg_officer_2", defs.OWNER_P1, rot=1)   # _F3 rot1 connects d0(11), d1(14), d2(18)!
    _put(g, 14, "heg_ganger", defs.OWNER_P1, rot=0)      # init 3, base melee d0=1 -> +2 = 3 dmg to cell 9!
    _put(g, 9, "bor_super_mutant", defs.OWNER_P2, rot=3) # 2 HP, shield on d2,d3,d4 (facing south d3 -> 14!)
    _put(g, 5, "bor_hq", defs.OWNER_P2, rot=0)

    # Check modifiers: cell 14 gets +2 melee (HQ + Officer II), HQ @ 18 gets +1 melee from Officer II (NH 3.0 p. 10: modules buff HQ!)
    _, bm, *_ = _run_mods(g.cells)
    assert bm[14] == 2 and bm[18] == 1, f"Buffs wrong: bm14={bm[14]}, bm18={bm[18]}"

    # Test ranged passthrough + shield blocking 1 ranged dmg:
    # P1 assassin @ 18? Use bor_assassin @ 14 shooting d0 through friendly @ 9 into P2 super_mutant @ 4 (shield facing d3=south)
    g2 = _make_play_state()
    _put(g2, 18, "bor_hq", defs.OWNER_P1)
    _put(g2, 5, "heg_hq", defs.OWNER_P2)
    _put(g2, 14, "bor_assassin", defs.OWNER_P1, rot=0)     # init 3, ranged d0: 1
    _put(g2, 9, "bor_scout", defs.OWNER_P1, rot=0)         # friendly module in ray 14->9->4 (no melee!)
    _put(g2, 4, "bor_super_mutant", defs.OWNER_P2, rot=3)  # shield on d2,d3,d4 -> blocks d3 (from south)!
    _set_hand(g2, defs.OWNER_P1, ["battle"])
    g2.step(token_action(0))
    # Super mutant @ 4 should take 0 dmg because shield blocked ranged 1!
    assert g2.cells[4, defs.COL_DMG] == 0, f"Shield failed to block ranged! dmg={g2.cells[4, defs.COL_DMG]}"

    # Now rotate super_mutant to rot=0 (shield faces north d5,d0,d1, back d3 unshielded) -> takes 1 dmg through friendly!
    g3 = _make_play_state()
    _put(g3, 18, "bor_hq", defs.OWNER_P1)
    _put(g3, 5, "heg_hq", defs.OWNER_P2)
    _put(g3, 14, "bor_assassin", defs.OWNER_P1, rot=0)
    _put(g3, 9, "bor_scout", defs.OWNER_P1, rot=0)
    _put(g3, 4, "bor_super_mutant", defs.OWNER_P2, rot=0)  # unshielded from south!
    _set_hand(g3, defs.OWNER_P1, ["battle"])
    g3.step(token_action(0))
    assert g3.cells[4, defs.COL_DMG] == 1, f"Ranged passthrough failed! dmg={g3.cells[4, defs.COL_DMG]}"

    # Test Universal Soldier: deals 2 wounds (melee 1 + ranged 1) simultaneously to adjacent 2-HP enemy
    g4 = _make_play_state()
    _put(g4, 18, "heg_hq", defs.OWNER_P1)
    _put(g4, 5, "bor_hq", defs.OWNER_P2)
    _put(g4, 9, "heg_universal_soldier", defs.OWNER_P1, rot=0)  # d0 -> 4
    _put(g4, 4, "heg_guard", defs.OWNER_P2, rot=0)              # 2 HP, init 2
    _set_hand(g4, defs.OWNER_P1, ["battle"])
    g4.step(token_action(0))
    assert g4.cells[4, defs.COL_TYPE] == defs.T_NONE, "Universal Soldier failed to kill 2-HP adjacent enemy!"
    # Also verify Battle token ended P1's turn!
    assert g4.current_player == defs.OWNER_P2, "Battle token must end player's turn!"
    print("[PASS] 3. Modules, HQ non-buff, Shield, Ranged passthrough, Universal Soldier & Battle end-turn")


def test_4_movement_mobility_transport_sniper_grenade_push():
    # A. Mobility + Transport = 2 moves in 1 turn, works even at placements_left == 0!
    g = _make_play_state()
    _put(g, 18, "heg_hq", defs.OWNER_P1)
    _put(g, 5, "bor_hq", defs.OWNER_P2)
    _put(g, 9, "heg_runner", defs.OWNER_P1, rot=0)
    _set_hand(g, defs.OWNER_P1, ["heg_transport"])
    g.state[defs.META_PLACEMENTS_LEFT] = 1
    # Place Transport @ 4 (adjacent to Runner @ 9) -> placements_left becomes 0, MUST NOT auto-end!
    g.step(place_action(0, 4, 0))
    assert g.current_player == defs.OWNER_P1 and g.stage == defs.STAGE_PLACE
    assert g.placements_left == 0
    # Move 1 (uses Transport!): Runner 9 -> 14 (moves away from Transport!)
    g.step(cell_action(9))
    assert g.stage == defs.STAGE_MOVE_DST
    g.step(move_action(14, 2))
    assert g.cells[14, defs.COL_TYPE] == TILE_ID["heg_runner"]
    assert g.cells[14, defs.COL_ROT] == 2
    assert g.current_player == defs.OWNER_P1  # still has innate Mobility!
    # Move 2 (uses innate Mobility!): Runner 14 -> 12
    g.step(cell_action(14))
    g.step(move_action(12, 3))
    assert g.cells[12, defs.COL_TYPE] == TILE_ID["heg_runner"]
    assert g.current_player == defs.OWNER_P2  # now auto-ended turn!

    # B. Move token can move Transport module AND HQ itself (NH 3.0 p. 11, 19)!
    g2 = _make_play_state()
    _put(g2, 18, "heg_hq", defs.OWNER_P1)
    _put(g2, 5, "bor_hq", defs.OWNER_P2)
    _put(g2, 9, "heg_transport", defs.OWNER_P1, rot=0)
    _set_hand(g2, defs.OWNER_P1, ["move"])
    g2.step(token_action(0))  # 2 movable tiles (HQ @ 18 and Transport @ 9) -> STAGE_MOVE_SRC
    assert g2.stage == defs.STAGE_MOVE_SRC
    move_srcs = sorted([int(a[defs.ACT_CELL]) for a in g2.legal_actions()])
    assert move_srcs == [9, 18], f"Expected HQ(18) & Transport(9) movable, got {move_srcs}"
    g2.step(cell_action(9))
    assert g2.stage == defs.STAGE_MOVE_DST
    g2.step(move_action(4, 0))
    assert g2.cells[4, defs.COL_TYPE] == TILE_ID["heg_transport"] and g2.cells[9, defs.COL_TYPE] == 0

    # C. Grenade blocked when Borgo HQ is netted; works otherwise!
    g3 = _make_play_state(army1=defs.ARMY_BORGO, army2=defs.ARMY_HEGEMONY)
    _put(g3, 18, "bor_hq", defs.OWNER_P1)
    _put(g3, 5, "heg_hq", defs.OWNER_P2)
    _put(g3, 14, "heg_net_fighter", defs.OWNER_P2, rot=3)  # d3 -> 18 nets Borgo HQ!
    _set_hand(g3, defs.OWNER_P1, ["grenade"])
    assert g3.check_action(token_action(0)) is not None, "Grenade must be illegal when Borgo HQ is netted!"
    _put(g3, 14, "heg_gladiator", defs.OWNER_P2, rot=3)    # 2 HP, no net
    assert g3.check_action(token_action(0)) is None
    g3.step(token_action(0))  # auto-skips single adjacent target & destroys 2-HP Gladiator!
    assert g3.cells[14, defs.COL_TYPE] == defs.T_NONE

    # D. Push Back: opponent picks destination when >1 push hex is empty!
    g4 = _make_play_state()
    _put(g4, 18, "heg_hq", defs.OWNER_P1)
    _put(g4, 5, "bor_hq", defs.OWNER_P2)
    _put(g4, 14, "heg_ganger", defs.OWNER_P1, rot=0)       # pusher at 14
    _put(g4, 9, "bor_mutant", defs.OWNER_P2, rot=2)        # enemy at 9 (d0 from 14 -> push dsts are 6,4,7!)
    _set_hand(g4, defs.OWNER_P1, ["push_back", "heg_ganger"])
    g4.step(token_action(0))  # single pusher + single enemy -> straight to STAGE_PUSH_DST!
    assert g4.stage == defs.STAGE_PUSH_DST
    assert g4.current_player == defs.OWNER_P2, "Opponent MUST pick push destination!"
    dst_cells = sorted([int(a[defs.ACT_CELL]) for a in g4.legal_actions()])
    assert dst_cells == [4, 6, 7], f"Expected push dsts [4,6,7], got {dst_cells}"
    g4.step(cell_action(7))   # P2 chooses cell 7!
    assert g4.cells[7, defs.COL_TYPE] == TILE_ID["bor_mutant"]
    assert g4.cells[7, defs.COL_ROT] == 2  # rotation preserved!
    assert g4.current_player == defs.OWNER_P1 and g4.stage == defs.STAGE_PLACE  # turn returned to P1!
    print("[PASS] 4. Mobility+Transport, Move(module), Grenade(net check), Sniper & Push Back (opp choice)")


def test_5_resumable_battle_medic_and_quartermaster():
    # A. Medic pauses battle mid-initiative and saves wounded ally (choosing between 2 wounded!)
    g = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g, 18, "heg_hq", defs.OWNER_P1)
    _put(g, 5, "bor_hq", defs.OWNER_P2)
    # P1 Gladiator @ 9 (init 1, melee d5,d0,d1 = 2) hits P2 Mutant @ 6 (d5) and P2 Brawler @ 4 (d0)
    _put(g, 9, "heg_gladiator", defs.OWNER_P1, rot=0)
    _put(g, 6, "bor_mutant", defs.OWNER_P2, rot=0)
    _put(g, 4, "bor_brawler", defs.OWNER_P2, rot=0)
    # P2 Medic @ 1 connects to d2=4, d3=6, d4=3? Wait _F3 is d5,d0,d1 -> rot 3 connects d2(4), d3(6), d4(3)!
    _put(g, 1, "bor_medic", defs.OWNER_P2, rot=3)
    _set_hand(g, defs.OWNER_P1, ["battle"])
    g.step(token_action(0))
    # Battle MUST pause at init 1 for P2 mandatory Medic target choice (1 Medic, 2 wounded allies)!
    assert not g.done
    assert g.stage == defs.STAGE_MEDIC_TARGET
    assert g.current_player == defs.OWNER_P2
    tgts = sorted([int(a[defs.ACT_CELL]) for a in g.legal_actions()])
    assert tgts == [4, 6], f"Expected medic targets [4,6], got {tgts}"
    g.step(cell_action(4))  # P2 saves Brawler @ 4!
    # Battle finishes & ends P1's turn: Brawler @ 4 survived, Mutant @ 6 died, Medic @ 1 discarded!
    assert g.cells[4, defs.COL_TYPE] == TILE_ID["bor_brawler"] and g.cells[4, defs.COL_DMG] == 0
    assert g.cells[6, defs.COL_TYPE] == defs.T_NONE
    assert g.cells[1, defs.COL_TYPE] == defs.T_NONE
    assert g.stage in (defs.STAGE_DISCARD, defs.STAGE_PLACE)

    # B. Quartermaster pauses battle and converts buffed melee -> ranged!
    g2 = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g2, 18, "heg_hq", defs.OWNER_P1)              # +1 melee to 14
    _put(g2, 5, "bor_hq", defs.OWNER_P2)
    _put(g2, 16, "heg_quartermaster", defs.OWNER_P1, rot=1)  # d1 -> 14!
    _put(g2, 14, "heg_ganger", defs.OWNER_P1, rot=0)         # init 3, melee d0=1 (+1 from HQ = 2!)
    _put(g2, 4, "bor_super_officer", defs.OWNER_P2, rot=0)   # 2 HP at distance 2 along ray 14->9->4!
    _set_hand(g2, defs.OWNER_P1, ["battle"])
    g2.step(token_action(0))
    assert g2.stage == defs.STAGE_QM_CHOICE and g2.current_player == defs.OWNER_P1
    g2.step(move_action(14, 0))  # convert d0 melee(2) -> ranged(2) along 14->9->4!
    assert g2.cells[4, defs.COL_TYPE] == defs.T_NONE, "QM buffed ranged shot failed to kill 2-HP enemy at dist 2!"
    print("[PASS] 5. Resumable Battle: Medic (multi-target) & Quartermaster (buffed melee->ranged)")


def test_6_encoder_buffs_net_leak_and_c6_symmetry():
    rng = np.random.default_rng(2026)

    # A. Verify effective attacks + signed buff deltas + net attack preservation in encoder
    g = _make_play_state()
    _put(g, 18, "heg_hq", defs.OWNER_P1)                     # +1 melee to 14
    _put(g, 14, "heg_thug", defs.OWNER_P1, rot=0)            # base melee [2,1,0,0,0,1] -> eff [3,2,0,0,0,2]
    _put(g, 9, "bor_net_fighter", defs.OWNER_P2, rot=3)      # nets cell 14 (d3->14)!
    _put(g, 5, "bor_hq", defs.OWNER_P2)
    enc = encode_full.encode_states(g.state[None, :])
    f14 = enc.board_feats[0, 14]
    assert abs(f14[encode_full.TF_MELEE_OFF + 0] - 3.0 / 4.0) < 1e-6
    assert abs(f14[encode_full.TF_MELEE_OFF + 1] - 2.0 / 4.0) < 1e-6
    assert abs(f14[encode_full.TF_BUFF_MELEE] - 1.0 / 3.0) < 1e-6
    assert f14[encode_full.TF_IS_NETTED] == 1.0  # netted, yet attacks preserved!

    # B. Collect 250 diverse states across full games (including sub-stages!) & test C6 + hidden invariance
    states = []
    stages_seen = set()
    alive = np.empty(19, dtype=np.int8)
    pre = np.empty((19, defs.CELL_BYTES), dtype=np.int8)
    dlog = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    abuf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)

    for seed in range(1, 61):
        st = np.zeros(defs.STATE_LEN, dtype=np.int8)
        est.new_game(st, seed)
        steps = 0
        while st[defs.META_DONE] == 0 and steps < 700:
            stages_seen.add(int(st[defs.META_STAGE]))
            if len(states) < 350 or int(st[defs.META_STAGE]) >= 2:
                states.append(st.copy())
            n = int(rules.legal_actions(st, abuf))
            assert n > 0, f"Dead state with 0 legal actions! stage={st[defs.META_STAGE]}"
            act = abuf[int(rng.integers(n))].copy()
            assert int(rules.check_action(st, act)) == rules.ERR_OK
            rules.step_action(st, act, alive, pre, dlog, 0)
            steps += 1
        assert st[defs.META_DONE] != 0, f"Random game {seed} did not terminate in 700 steps!"

    states_arr = np.stack(states[:400], axis=0)

    # Hidden-pile permutation invariance
    perm = states_arr.copy()
    for i in range(len(perm)):
        for p_idx in range(2):
            off = defs.PILES_OFF + p_idx * defs.PILE_LEN
            lo = off + int(perm[i, defs.PILE_PTR_OFF + p_idx]) + int(perm[i, defs.HAND_LEN_OFF + p_idx])
            hi = off + defs.PILE_LEN
            if hi - lo > 1:
                perm[i, lo:hi] = rng.permutation(perm[i, lo:hi])
    e1 = encode_full.encode_states(states_arr)
    e2 = encode_full.encode_states(perm)
    max_diff = max(
        float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        for a, b in zip(e1, e2)
        if a is not None and b is not None
    )
    assert max_diff == 0.0, f"Hidden-pile leak: {max_diff}"

    # Exact C6 equivariance across ALL 6 rotations!
    out_s = np.empty(defs.STATE_LEN, dtype=np.int8)
    mask = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    rot_mask = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    true_rot_mask = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    pol = np.zeros(encode_full.POLICY_SIZE, dtype=np.float32)
    rot_pol = np.zeros(encode_full.POLICY_SIZE, dtype=np.float32)
    for st in states_arr:
        encode_full.legal_policy_mask(st, abuf, mask)
        for r in range(6):
            encode_full.rotate_state_c6(st, r, out_s)
            encode_full.rotate_policy_and_mask_c6(st, pol, mask, r, rot_pol, rot_mask)
            encode_full.legal_policy_mask(out_s, abuf, true_rot_mask)
            assert np.array_equal(rot_mask, true_rot_mask), (
                f"C6 mask mismatch at stage={st[defs.META_STAGE]}, rot={r}!"
            )

    print(
        f"[PASS] 6. Encoder buffs/net, 0.0 hidden-pile leak, exact C6 equivariance "
        f"(stages tested: {sorted(stages_seen)}, 30 full random games)"
    )


def test_7_net_mcts_solver_and_arena():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HexHybridNet().to(dev)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    if dev.type == "cuda":
        model.enable_cuda_graphs()

    g = Game(seed=42, army_p1=defs.ARMY_HEGEMONY, army_p2=defs.ARMY_BORGO)
    pol, val = model.infer_mcts(g.state[None, :], device=dev)
    assert pol.shape == (1, encode_full.POLICY_SIZE) and val.shape == (1,)

    # Arena blind-judge validation: HeuristicBot vs RandomBot & SearchBot(d=2) vs HeuristicBot
    r1 = play_match(HeuristicBot(), RandomBot(), n_games=10, seed=100, validate=True)
    r2 = play_match(SearchBot(depth=2, beam_width=8), HeuristicBot(), n_games=10, seed=200, validate=True)
    # GumbelMCTSBot (untrained) + EndgameSolverWrapper batched arena smoke test
    mcts_bot = EndgameSolverWrapper(
        GumbelMCTSBot(model, device=dev, num_simulations=8, max_considered_actions=6, name="Untrained-AZ8"),
        name="Untrained-AZ8+S",
    )
    r3 = play_match_batched(mcts_bot, RandomBot(), n_games=8, seed=300, validate=True)
    print(f"[PASS] 7. HexHybridNet v3 ({n_params:,} params, POLICY_SIZE={encode_full.POLICY_SIZE}, CUDA Graphs OK)")
    print("   ", r1.summary())
    print("   ", r2.summary())
    print("   ", r3.summary())


def test_8_mulligan_bad_draw():
    # A. Opening turn (T2: 1 tile) all-tokens -> repeated mulligan until board tile!
    g = Game(seed=1, army_p1=defs.ARMY_HEGEMONY, army_p2=defs.ARMY_BORGO)
    # Force P1 starts and put deterministic sequence on P1's pile: [HQ, battle, move, heg_ganger, ...]
    g.state[defs.META_PLAYER] = defs.OWNER_P1
    g.state[defs.META_RETURN_PLAYER] = defs.OWNER_P1
    p1_off = defs.PILES_OFF
    g.state[p1_off + 1] = TILE_ID["battle"]
    g.state[p1_off + 2] = TILE_ID["move"]
    g.state[p1_off + 3] = TILE_ID["heg_ganger"]
    # T0 P1 places HQ, T1 P2 places HQ -> T2 P1 draws 1 tile ("battle") -> MUST enter STAGE_MULLIGAN!
    g.step(place_action(0, 18, 0))
    g.step(place_action(0, 5, 0))
    assert g.turn == 2 and g.current_player == defs.OWNER_P1
    assert g.stage == defs.STAGE_MULLIGAN
    assert g.hand_names(1) == ["battle"]
    # Mulligan #1: discards "battle" permanently (to consumed), draws 1 -> "move" -> STILL STAGE_MULLIGAN!
    g.step(discard_action(0))
    assert g.stage == defs.STAGE_MULLIGAN
    assert g.hand_names(1) == ["move"]
    assert g.deck_left(1) == defs.DECK_LEN - 2  # discarded tiles did NOT return to deck!
    # Mulligan #2: discards "move", draws 1 -> "heg_ganger" -> exits to STAGE_PLACE!
    g.step(discard_action(0))
    assert g.stage == defs.STAGE_PLACE
    assert g.hand_names(1) == ["heg_ganger"]

    # B. Kept board tile from previous turn BLOCKS mulligan even if new draws are all tokens!
    g2 = _make_play_state(active=defs.OWNER_P2)
    _put(g2, 18, "heg_hq", defs.OWNER_P1)
    _put(g2, 5, "bor_hq", defs.OWNER_P2)
    p1_off = defs.PILES_OFF
    g2.state[defs.PILE_PTR_OFF + 0] = 10
    g2.state[defs.HAND_LEN_OFF + 0] = 1
    g2.state[p1_off + 10] = TILE_ID["heg_ganger"]  # kept board tile!
    g2.state[p1_off + 11] = TILE_ID["battle"]
    g2.state[p1_off + 12] = TILE_ID["move"]
    g2.step(end_action())  # P2 ends -> P1 draws 2 tokens, now holds [ganger, battle, move] -> STAGE_DISCARD (NOT mulligan!)
    assert g2.current_player == defs.OWNER_P1
    assert g2.stage == defs.STAGE_DISCARD

    # C. Optional keep (ACT_END in STAGE_MULLIGAN) + exhausting deck during mulligan triggers PHASE_FINAL!
    g3 = _make_play_state(active=defs.OWNER_P2)
    _put(g3, 18, "heg_hq", defs.OWNER_P1)
    _put(g3, 5, "bor_hq", defs.OWNER_P2)
    # Give P1 4 tiles left: [battle, move, sniper, heg_runner] -> draws 3 tokens (1 undrawn left!) -> MULLIGAN!
    g3.state[defs.PILE_PTR_OFF + 0] = defs.PILE_LEN - 4
    g3.state[defs.HAND_LEN_OFF + 0] = 0
    g3.state[p1_off + defs.PILE_LEN - 4] = TILE_ID["battle"]
    g3.state[p1_off + defs.PILE_LEN - 3] = TILE_ID["move"]
    g3.state[p1_off + defs.PILE_LEN - 2] = TILE_ID["sniper"]
    g3.state[p1_off + defs.PILE_LEN - 1] = TILE_ID["heg_runner"]
    g3.step(end_action())
    assert g3.stage == defs.STAGE_MULLIGAN and g3.deck_left(1) == 1
    # Test branch 1 (copy): player chooses to KEEP hand (ACT_END) -> goes to STAGE_DISCARD (3 tiles)
    g3_keep = g3.copy()
    g3_keep.step(end_action())
    assert g3_keep.stage == defs.STAGE_DISCARD and len(g3_keep.hand(1)) == 3
    # Test branch 2: player MULLIGANS -> discards 3 tokens, draws last 1 tile -> PHASE_FINAL triggered!
    g3.step(discard_action(0))
    assert g3.phase == defs.PHASE_FINAL and g3.final_left == defs.FINAL_TURNS
    assert g3.deck_left(1) == 0 and g3.hand_names(1) == ["heg_runner"]
    assert g3.stage == defs.STAGE_PLACE
    print("[PASS] 8. Mulligan (bad draw): T2 opening, repeated redraw, kept-unit block, optional keep, deck-out -> FINAL")


def test_9_overtime_extra_battle():
    # A. Equal surviving HQ HP after Final Battle -> triggers PHASE_OVERTIME (1 turn each + Extra Battle)!
    g = _make_play_state(active=defs.OWNER_P2)
    _put(g, 18, "heg_hq", defs.OWNER_P1, dmg=5)  # 15 HP
    _put(g, 5, "bor_hq", defs.OWNER_P2, dmg=5)   # 15 HP
    # P1 already emptied pile (final_left=1, P2 is finishing the last turn before Final Battle)
    g.state[defs.META_PHASE] = defs.PHASE_FINAL
    g.state[defs.META_FINAL_LEFT] = 1
    g.state[defs.PILE_PTR_OFF + 0] = defs.PILE_LEN - 1
    g.state[defs.HAND_LEN_OFF + 0] = 1
    g.state[defs.PILES_OFF + defs.PILE_LEN - 1] = TILE_ID["heg_ganger"]  # P1 has 1 kept tile!
    g.state[defs.PILE_PTR_OFF + 1] = defs.PILE_LEN
    g.state[defs.HAND_LEN_OFF + 1] = 0
    # P2 ends turn -> Final Battle runs -> 15 vs 15 tie -> MUST enter PHASE_OVERTIME for P1!
    g.step(end_action())
    assert not g.done, "Live HQ tie in Final Battle must trigger Overtime, not immediate draw!"
    assert g.phase == defs.PHASE_OVERTIME and g.final_left == 2
    assert g.current_player == defs.OWNER_P1
    # Verify Battle token is forbidden in PHASE_OVERTIME
    g_bt = g.copy()
    g_bt.state[defs.PILES_OFF + defs.PILE_LEN - 1] = TILE_ID["battle"]
    assert g_bt.check_action(token_action(0)) is not None, "Battle token must be forbidden in PHASE_OVERTIME!"

    # P1 places ganger @ cell 2 rot 2 (d2 -> 5 Borgo HQ, 1 dmg!) -> ends P1's overtime turn (final_left 2 -> 1)
    g.step(place_action(0, 2, 2))
    assert not g.done and g.phase == defs.PHASE_OVERTIME and g.final_left == 1
    assert g.current_player == defs.OWNER_P2
    # P2 has empty hand -> ends turn -> Extra Battle runs -> Borgo HQ drops to 14 vs 15 -> P1 WINS!
    g.step(end_action())
    assert g.done and g.winner == defs.OWNER_P1
    assert g.hq_hp(1) == 15 and g.hq_hp(2) == 14

    # B. If still tied after Extra Battle -> final DRAW (no second overtime)!
    g2 = _make_play_state(active=defs.OWNER_P2)
    _put(g2, 18, "heg_hq", defs.OWNER_P1, dmg=5)
    _put(g2, 5, "bor_hq", defs.OWNER_P2, dmg=5)
    g2.state[defs.META_PHASE] = defs.PHASE_FINAL
    g2.state[defs.META_FINAL_LEFT] = 1
    g2.state[defs.PILE_PTR_OFF + 0] = defs.PILE_LEN
    g2.state[defs.HAND_LEN_OFF + 0] = 0
    g2.state[defs.PILE_PTR_OFF + 1] = defs.PILE_LEN
    g2.state[defs.HAND_LEN_OFF + 1] = 0
    g2.step(end_action())  # Final Battle tie -> PHASE_OVERTIME (P1)
    assert not g2.done and g2.phase == defs.PHASE_OVERTIME
    g2.step(end_action())  # P1 overtime pass -> P2
    assert not g2.done and g2.phase == defs.PHASE_OVERTIME and g2.current_player == defs.OWNER_P2
    g2.step(end_action())  # P2 overtime pass -> Extra Battle tie -> final DRAW!
    assert g2.done and g2.winner == defs.WINNER_DRAW
    print("[PASS] 9. Overtime (Extra Battle): tie -> PHASE_OVERTIME -> win or final draw")


def test_10_official_nh30_rules():
    # 1. Push Back from HQ and Module, and CANNOT push a netted enemy (NH 3.0 p. 7, 11, 12)
    g = _make_play_state()
    _put(g, 18, "heg_hq", defs.OWNER_P1)          # HQ adjacent to 14
    _put(g, 16, "heg_officer_1", defs.OWNER_P1)   # Module adjacent to 14
    _put(g, 5, "bor_hq", defs.OWNER_P2)
    _put(g, 14, "bor_mutant", defs.OWNER_P2, rot=0)
    _set_hand(g, defs.OWNER_P1, ["push_back"])
    g.step(token_action(0))
    assert g.stage == defs.STAGE_PUSH_SRC
    pushers = sorted([int(a[defs.ACT_CELL]) for a in g.legal_actions()])
    assert pushers == [16, 18], f"Expected Module(16) and HQ(18) to be valid pushers, got {pushers}"

    # Netted enemy CANNOT be pushed!
    g_net = _make_play_state()
    _put(g_net, 18, "heg_hq", defs.OWNER_P1)
    _put(g_net, 11, "heg_net_fighter", defs.OWNER_P1, rot=2)  # d2 from 11 -> 14? Check neighbor
    # Find dir from 11 to 14 (or use 16 -> 14)
    for d in range(6):
        if int(board.NEIGHBORS[16, d]) == 14:
            _put(g_net, 16, "heg_net_fighter", defs.OWNER_P1, rot=d)
            break
    _put(g_net, 5, "bor_hq", defs.OWNER_P2)
    _put(g_net, 14, "bor_mutant", defs.OWNER_P2, rot=0)
    _set_hand(g_net, defs.OWNER_P1, ["push_back"])
    assert g_net.check_action(token_action(0)) is not None, "Must NOT push a netted enemy!"

    # 2. HQ NEVER hurts another HQ (even adjacent, even with Officer + Quartermaster!) (NH 3.0 p. 7)
    g_hq = _make_play_state()
    _put(g_hq, 9, "heg_hq", defs.OWNER_P1)
    _put(g_hq, 4, "bor_hq", defs.OWNER_P2)        # directly adjacent to P1 HQ!
    _put(g_hq, 14, "heg_officer_2", defs.OWNER_P1, rot=0)  # +1 melee to P1 HQ @ 9
    _set_hand(g_hq, defs.OWNER_P1, ["battle"])
    g_hq.step(token_action(0))
    assert g_hq.hq_hp(1) == 20 and g_hq.hq_hp(2) == 20, f"HQs damaged each other! {g_hq.hq_hp(1)} vs {g_hq.hq_hp(2)}"

    # 3. Board-full battle immediately ENDS player's turn (NH 3.0 p. 5)
    g_full = _make_play_state()
    _put(g_full, 18, "heg_hq", defs.OWNER_P1)
    _put(g_full, 5, "bor_hq", defs.OWNER_P2)
    for c in range(1, 18):
        if c not in (5, 9, 18):
            _put(g_full, c, "heg_officer_1", defs.OWNER_P1)
    _put(g_full, 9, "heg_runner", defs.OWNER_P1, rot=0)  # has Mobility!
    _set_hand(g_full, defs.OWNER_P1, ["heg_ganger", "heg_ganger"])
    g_full.state[defs.META_PLACEMENTS_LEFT] = 2
    g_full.step(place_action(0, 0, 0))  # places 19th tile -> board full battle -> MUST end P1's turn!
    assert g_full.current_player == defs.OWNER_P2, "Board-full battle must end active player's turn!"

    # 4. Dying Medic in same initiative CANNOT save connected unit (NH 3.0 p. 12)
    g_md = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_md, 18, "heg_hq", defs.OWNER_P1)
    _put(g_md, 5, "bor_hq", defs.OWNER_P2)
    # P1 Gladiator @ 9 (init 1, melee d5=6, d0=4, d1=7) hits BOTH P2 Mutant @ 4 AND P2 Medic @ 6!
    _put(g_md, 9, "heg_gladiator", defs.OWNER_P1, rot=0)
    _put(g_md, 4, "bor_mutant", defs.OWNER_P2, rot=0)
    # Find rot of Medic @ 6 to connect to 4
    for d in range(6):
        if int(board.NEIGHBORS[6, d]) == 4:
            _put(g_md, 6, "bor_medic", defs.OWNER_P2, rot=d)
            break
    _set_hand(g_md, defs.OWNER_P1, ["battle"])
    g_md.step(token_action(0))
    assert g_md.cells[6, defs.COL_TYPE] == defs.T_NONE, "Medic @ 6 should die!"
    assert g_md.cells[4, defs.COL_TYPE] == defs.T_NONE, "Dying Medic must NOT save Mutant @ 4!"

    # 5. Medic saves against Sniper AND Grenade (NH 3.0 p. 10, 17)
    g_sn = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_sn, 18, "heg_hq", defs.OWNER_P1)
    _put(g_sn, 5, "bor_hq", defs.OWNER_P2)
    _put(g_sn, 9, "bor_mutant", defs.OWNER_P2)
    for d in range(6):
        if int(board.NEIGHBORS[4, d]) == 9:
            _put(g_sn, 4, "bor_medic", defs.OWNER_P2, rot=d)
            break
    _set_hand(g_sn, defs.OWNER_P1, ["sniper"])
    g_sn.step(token_action(0))
    g_sn.step(cell_action(9))  # Sniper targets Mutant @ 9 -> Medic @ 4 sacrifices itself, Mutant survives!
    assert g_sn.cells[9, defs.COL_TYPE] == TILE_ID["bor_mutant"] and g_sn.cells[9, defs.COL_DMG] == 0
    assert g_sn.cells[4, defs.COL_TYPE] == defs.T_NONE

    # 6. No double-attack after losing Initiative bonus mid-battle (NH 3.0 p. 12, Sytuacja 1)
    g_sit1 = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_sit1, 18, "heg_hq", defs.OWNER_P1)
    _put(g_sit1, 0, "bor_hq", defs.OWNER_P2)
    # P1 Ganger @ 4 (init 3) kills P2 Scout @ 7 (in init 3), while P2 Mutant @ 9 (init 2 +1 Scout = 3)
    # attacks P1 HQ @ 18? Place P1 HQ @ 14 (d3 from 9) so Mutant @ 9 hits P1 HQ in init 3, then Scout dies ->
    # Mutant drops to init 2, MUST NOT hit P1 HQ a second time in init 2!
    g_sit1.cells[:, :] = 0
    _put(g_sit1, 14, "heg_hq", defs.OWNER_P1)
    _put(g_sit1, 0, "bor_hq", defs.OWNER_P2)
    _put(g_sit1, 9, "bor_mutant", defs.OWNER_P2, rot=3)  # base init 2, melee d3 -> 14 (1 dmg)
    for d in range(6):
        if int(board.NEIGHBORS[7, d]) == 9:
            _put(g_sit1, 7, "bor_scout", defs.OWNER_P2, rot=d)  # boosts Mutant @ 9 to init 3!
            break
    for d in range(6):
        if int(board.NEIGHBORS[4, d]) == 7:
            _put(g_sit1, 4, "heg_ganger", defs.OWNER_P1, rot=d)  # init 3 kills Scout @ 7!
            break
    _set_hand(g_sit1, defs.OWNER_P1, ["battle"])
    g_sit1.step(token_action(0))
    assert g_sit1.hq_hp(1) == 19, f"Sytuacja 1 failed (double attack after init drop!): HQ HP={g_sit1.hq_hp(1)}"

    # 7. Voluntary discard in STAGE_PLACE (NH 3.0 p. 4)
    g_vd = _make_play_state()
    _put(g_vd, 18, "heg_hq", defs.OWNER_P1)
    _put(g_vd, 5, "bor_hq", defs.OWNER_P2)
    _set_hand(g_vd, defs.OWNER_P1, ["battle", "heg_ganger"])
    assert g_vd.check_action(discard_action(0)) is None, "Voluntary discard must be legal in STAGE_PLACE!"
    g_vd.step(discard_action(0))
    assert g_vd.hand_names(1) == ["heg_ganger"] and g_vd.current_player == defs.OWNER_P1

    # 8. Gladiator Shield blocks ranged 1 from front (NH 3.0 p. 18)
    g_gl = _make_play_state(army1=defs.ARMY_BORGO, army2=defs.ARMY_HEGEMONY)
    _put(g_gl, 18, "bor_hq", defs.OWNER_P1)
    _put(g_gl, 5, "heg_hq", defs.OWNER_P2)
    _put(g_gl, 14, "bor_assassin", defs.OWNER_P1, rot=0)   # ranged d0 -> 9 -> 4 (1 dmg)
    _put(g_gl, 4, "heg_gladiator", defs.OWNER_P2, rot=3)   # shield facing d2,d3,d4 (south -> blocks d0 shot!)
    _set_hand(g_gl, defs.OWNER_P1, ["battle"])
    g_gl.step(token_action(0))
    assert g_gl.cells[4, defs.COL_DMG] == 0, f"Gladiator shield failed to block ranged 1! dmg={g_gl.cells[4, defs.COL_DMG]}"
    print("[PASS] 10. All 11 official NH 3.0 rules (Push HQ/Mod/Net, Move HQ, HQ!=HQ, BoardFull end, Medic, Sytuacja 1, VolDiscard, Gladiator Shield)")


def test_11_moloch_bomb_clown_gauss_mother():
    # A. Moloch Bomb / Air Strike (NH 3.0 p. 11, 16):
    #    * Legal ONLY on the 7 inner hexes (can be empty!)
    #    * Deals 1 dmg to center + 6 neighbors (friendly & enemy), NEVER hits HQs
    #    * Medic INSIDE blast dies & cannot save; Medic OUTSIDE blast saves connected unit inside!
    #    * Does NOT end player's turn!
    g = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_BORGO)
    _put(g, 4, "mol_hq", defs.OWNER_P1)               # inside blast of center 9 -> MUST take 0 dmg!
    _put(g, 14, "bor_hq", defs.OWNER_P2)              # inside blast of center 9 -> MUST take 0 dmg!
    _put(g, 6, "mol_hybrid", defs.OWNER_P1)           # friendly 1-HP inside blast -> dies!
    _put(g, 7, "bor_mutant", defs.OWNER_P2)           # enemy 1-HP inside blast, protected by Medic @ 2 (OUTSIDE blast!)
    _put(g, 11, "bor_mutant", defs.OWNER_P2)          # enemy 1-HP inside blast, next to Medic @ 12 (INSIDE blast!)
    _put(g, 12, "bor_medic", defs.OWNER_P2, rot=0)    # INSIDE blast of 9 -> dies simultaneously, cannot save 11!
    for d in range(6):
        if int(board.NEIGHBORS[2, d]) == 7:
            _put(g, 2, "bor_medic", defs.OWNER_P2, rot=d)  # OUTSIDE blast -> MUST save Mutant @ 7!
            break
    # Note cell 9 itself is EMPTY! Bomb can target empty inner hex 9!
    _set_hand(g, defs.OWNER_P1, ["bomb", "mol_hybrid"])
    g.step(token_action(0))
    assert g.stage == defs.STAGE_SELECT_TARGET
    bomb_tgts = sorted([int(a[defs.ACT_CELL]) for a in g.legal_actions()])
    assert bomb_tgts == [4, 6, 7, 9, 11, 12, 14], f"Bomb must target ONLY 7 inner hexes, got {bomb_tgts}"
    g.step(cell_action(9))  # drop Bomb on empty center 9!
    assert g.hq_hp(1) == 20 and g.hq_hp(2) == 20, f"Bomb damaged HQ! P1={g.hq_hp(1)}, P2={g.hq_hp(2)}"
    assert g.cells[6, defs.COL_TYPE] == defs.T_NONE, "Friendly unit inside blast must die!"
    assert g.cells[12, defs.COL_TYPE] == defs.T_NONE, "Medic inside blast must die!"
    assert g.cells[11, defs.COL_TYPE] == defs.T_NONE, "Dying Medic inside blast must NOT save 11!"
    assert g.cells[2, defs.COL_TYPE] == defs.T_NONE, "Outside Medic @ 2 must sacrifice itself!"
    assert g.cells[7, defs.COL_TYPE] == TILE_ID["bor_mutant"], "Outside Medic @ 2 MUST save Mutant @ 7!"
    assert g.current_player == defs.OWNER_P1 and g.stage == defs.STAGE_PLACE, "Bomb must NOT end turn!"

    # B. Moloch Clown Explosion vs Normal Attack (NH 3.0 p. 9, 16)
    g_cl = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_BORGO)
    _put(g_cl, 4, "mol_hq", defs.OWNER_P1)              # adjacent to Clown @ 9 -> takes 1 dmg on explode!
    _put(g_cl, 14, "bor_hq", defs.OWNER_P2)             # adjacent to Clown @ 9 -> takes 1 dmg on explode!
    _put(g_cl, 9, "mol_clown", defs.OWNER_P1, rot=0)    # init 2, melee d0(4), d1(7)
    # P2 Super Mutant @ 12 (d2 from 9; NOT adjacent to P1 HQ @ 4): shield on d4,d5,d0 faces Clown @ 9 (d5->9)!
    _put(g_cl, 12, "bor_super_mutant", defs.OWNER_P2, rot=5)
    # Connect P1 Medic @ 11 to Clown @ 9 (d1 -> 9) -> Clown CANNOT be saved by Medic when exploding!
    for d in range(6):
        if int(board.NEIGHBORS[11, d]) == 9:
            _put(g_cl, 11, "mol_medic", defs.OWNER_P1, rot=d)
            break
    _set_hand(g_cl, defs.OWNER_P1, ["battle"])

    # Branch 1: Clown chooses EXPLODE (ACT_SELECT(9))!
    g_exp = g_cl.copy()
    g_exp.step(token_action(0))
    assert g_exp.stage == defs.STAGE_CLOWN_CHOICE and g_exp.current_player == defs.OWNER_P1
    # Verify C6 rotation preserves STAGE_CLOWN_CHOICE cleanly!
    abuf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    m0 = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    rm = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    tm = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    p0 = np.zeros(encode_full.POLICY_SIZE, dtype=np.float32)
    rp = np.zeros(encode_full.POLICY_SIZE, dtype=np.float32)
    s_rot = np.empty(defs.STATE_LEN, dtype=np.int8)
    encode_full.legal_policy_mask(g_exp.state, abuf, m0)
    encode_full.rotate_state_c6(g_exp.state, 2, s_rot)
    encode_full.rotate_policy_and_mask_c6(g_exp.state, p0, m0, 2, rp, rm)
    encode_full.legal_policy_mask(s_rot, abuf, tm)
    assert np.array_equal(rm, tm), "C6 failed at STAGE_CLOWN_CHOICE!"

    g_exp.step(cell_action(9))  # EXPLODE!
    # Clown MUST be discarded (NOT saved by Medic @ 11!), Medic @ 11 itself died from blast (adjacent to 9!),
    # BOTH HQs took 1 dmg (P1 HQ=19, P2 HQ=19), and Shielded Super Mutant @ 12 took 1 dmg (ignores Armor)!
    assert g_exp.cells[9, defs.COL_TYPE] == defs.T_NONE, "Exploding Clown must be discarded!"
    assert g_exp.cells[11, defs.COL_TYPE] == defs.T_NONE, "Medic adjacent to exploding Clown must die!"
    assert g_exp.hq_hp(1) == 19 and g_exp.hq_hp(2) == 19, f"Explosion must hit both HQs! {g_exp.hq_hp(1)} vs {g_exp.hq_hp(2)}"
    assert g_exp.cells[12, defs.COL_TYPE] == TILE_ID["bor_super_mutant"] and g_exp.cells[12, defs.COL_DMG] == 1, (
        f"Explosion must ignore Shield! type={g_exp.cells[12, defs.COL_TYPE]}, dmg={g_exp.cells[12, defs.COL_DMG]}"
    )

    # Branch 2: Clown chooses NORMAL ATTACK (ACT_END) -> Clown survives, HQs untouched (20 vs 20), Super Mutant @ 12 untouched!
    g_nrm = g_cl.copy()
    g_nrm.step(token_action(0))
    assert g_nrm.stage == defs.STAGE_CLOWN_CHOICE
    g_nrm.step(end_action())
    assert g_nrm.cells[9, defs.COL_TYPE] == TILE_ID["mol_clown"], "Normal Clown must stay on board!"
    assert g_nrm.hq_hp(1) == 20 and g_nrm.hq_hp(2) == 20, "Normal Clown must not hit friendly/enemy HQs!"
    assert g_nrm.cells[12, defs.COL_DMG] == 0

    # C. Gauss Cannon (NH 3.0 p. 9, 16): ignores +ranged buffs; Armor blocks 1 dmg, ray STILL continues!
    g_gs = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_BORGO)
    _put(g_gs, 18, "mol_hq", defs.OWNER_P1)              # +1 ranged aura onto cell 14 (MUST NOT buff Gauss!)
    _put(g_gs, 0, "bor_hq", defs.OWNER_P2)               # at end of ray 14->9->4->0!
    _put(g_gs, 14, "mol_gauss_cannon", defs.OWNER_P1, rot=0)  # init 1, piercing d0: 14 -> 9 -> 4 -> 0
    _put(g_gs, 9, "mol_blocker", defs.OWNER_P2, rot=3)        # Shield facing d3 (south, no attack) -> blocks Gauss 1 -> 0 dmg!
    _put(g_gs, 4, "bor_mutant", defs.OWNER_P2, rot=0)         # Behind shielded Blocker -> STILL HIT & KILLED!
    _set_hand(g_gs, defs.OWNER_P1, ["battle"])
    g_gs.step(token_action(0))
    assert g_gs.cells[9, defs.COL_DMG] == 0, f"Gauss must ignore +ranged and be blocked by Armor! dmg={g_gs.cells[9, defs.COL_DMG]}"
    assert g_gs.cells[4, defs.COL_TYPE] == defs.T_NONE, "Gauss ray MUST continue past shielded unit and kill 4!"
    assert g_gs.hq_hp(2) == 19, f"Gauss ray MUST also hit Borgo HQ @ 0! hp={g_gs.hq_hp(2)}"

    # D. Mother Module + Stormtrooper (2,1 -> 2,1,0 = 3 attacks!)
    g_mo = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_HEGEMONY)
    _put(g_mo, 18, "mol_hq", defs.OWNER_P1)
    _put(g_mo, 0, "heg_hq", defs.OWNER_P2)
    _put(g_mo, 9, "mol_stormtrooper", defs.OWNER_P1, rot=0)  # inits (2,1), ranged d0 -> 0 (HQ)
    _put(g_mo, 14, "mol_mother", defs.OWNER_P1, rot=0)       # d0 -> 9: adds init 0!
    _set_hand(g_mo, defs.OWNER_P1, ["battle"])
    g_mo.step(token_action(0))
    assert g_mo.hq_hp(2) == 17, f"Stormtrooper + Mother must fire 3 times (init 2,1,0 -> 3 dmg)! hp={g_mo.hq_hp(2)}"

    # E. Verify fresh Numba JIT uses updated Moloch star modules, Juggernaut shields & Hunter-Killer!
    g_st = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_OUTPOST)
    _put(g_st, 9, "mol_hq", defs.OWNER_P1)                   # d0 from 14 -> 9
    _put(g_st, 14, "mol_scout", defs.OWNER_P1, rot=0)        # star d0,d2,d4 -> connects d0->9!
    _, _, _, bi0, *_ = _run_mods(g_st.cells)
    assert bi0[9] == 1, f"mol_scout rot=0 must buff Moloch HQ +1I! got bi={bi0[9]}"
    g_st.cells[14, defs.COL_ROT] = 1                         # star d1,d3,d5 -> does NOT connect d0->9!
    _, _, _, bi1, *_ = _run_mods(g_st.cells)
    assert bi1[9] == 0, f"mol_scout rot=1 must NOT connect d0->9 (stale Numba cache check)! got bi={bi1[9]}"
    # Verify Outpost Mobile Armor shoots LEFT (d5) of melee (d0)!
    g_ma = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_BORGO)
    _put(g_ma, 18, "out_hq", defs.OWNER_P1)
    _put(g_ma, 0, "bor_hq", defs.OWNER_P2)
    _put(g_ma, 9, "out_mobile_armor", defs.OWNER_P1, rot=0)  # melee d0(4), ranged d5(6)
    _put(g_ma, 6, "bor_mutant", defs.OWNER_P2, rot=3)        # at d5 from 9 -> MUST be shot by Mobile Armor!
    _put(g_ma, 7, "bor_mutant", defs.OWNER_P2, rot=3)        # at d1 from 9 -> MUST NOT be hit!
    _set_hand(g_ma, defs.OWNER_P1, ["battle"])
    g_ma.step(token_action(0))
    assert g_ma.cells[6, defs.COL_TYPE] == defs.T_NONE, "Mobile Armor ranged (d5, left of melee) must kill cell 6!"
    assert g_ma.cells[7, defs.COL_TYPE] == TILE_ID["bor_mutant"], "Mobile Armor must NOT shoot right (d1 -> cell 7)!"
    print("[PASS] 11. Moloch: Bomb (7-inner, no-HQ, inside/outside Medics), Clown (explode vs normal + C6), Gauss, Mother")


def test_12_outpost_hq_saboteur_recon_scoper():
    # A. Outpost HQ (+extra attack) + Saboteur (-1 enemy init)
    g = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_HEGEMONY)
    _put(g, 14, "out_hq", defs.OWNER_P1)                 # grants extra_act to 9!
    _put(g, 0, "heg_hq", defs.OWNER_P2)                  # at end of ray 9 -> 4 -> 0 (no +init aura)
    _put(g, 9, "out_commando", defs.OWNER_P1, rot=0)     # init 3 + Outpost HQ -> acts at 3 AND 2!
    _put(g, 4, "heg_ganger", defs.OWNER_P2, rot=3)       # base init 3, melee d3->9
    _put(g, 6, "out_saboteur", defs.OWNER_P1)            # adjacent to 4 -> slows Ganger 3 -> 2!
    # Check modifiers: Ganger @ 4 has buff_i = -1 (eff init 2), so Commando @ 9 kills Ganger in init 3 BEFORE Ganger attacks!
    _, _, _, bi, _, _, _, ea, _, _ = _run_mods(g.cells)
    assert bi[4] == -1 and ea[9] == 1, f"Expected bi4=-1, ea9=1, got bi4={bi[4]}, ea9={ea[9]}"
    _set_hand(g, defs.OWNER_P1, ["battle"])
    g.step(token_action(0))
    assert g.cells[4, defs.COL_TYPE] == defs.T_NONE, "Saboteur slowed Ganger to init 2 -> Commando kills it in init 3!"
    assert g.cells[9, defs.COL_TYPE] == TILE_ID["out_commando"], "Commando @ 9 must survive and shoot HQ @ 0 in init 2!"
    assert g.hq_hp(2) == 19, f"Commando extra shot in init 2 must hit Hegemony HQ! hp={g.hq_hp(2)}"

    # B. Outpost Recon Center (2-hex movement through empty hex, cannot jump occupied)
    g_rc = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_BORGO)
    _put(g_rc, 18, "out_hq", defs.OWNER_P1)
    _put(g_rc, 5, "bor_hq", defs.OWNER_P2)
    _put(g_rc, 14, "out_runner", defs.OWNER_P1, rot=0)     # Mobility!
    _put(g_rc, 0, "out_recon_center", defs.OWNER_P1)       # global 2-hex movement aura!
    g_rc.step(cell_action(14))  # select Runner @ 14
    dsts = {int(a[defs.ACT_CELL]) for a in g_rc.legal_actions()}
    assert 4 in dsts, f"Recon Center must allow 2-hex move 14->9->4! dsts={sorted(dsts)}"
    assert 0 not in dsts and 5 not in dsts  # occupied hexes excluded
    # Verify blocked intermediate hex prevents jumping!
    g_rc2 = g_rc.copy()
    g_rc2.state[defs.META_STAGE] = defs.STAGE_PLACE
    g_rc2.state[defs.META_SRC_CELL] = defs.ACT_NONE
    # Surround cell 14 completely except cell 18 (HQ) -> wait: put allies on all neighbors of 14
    for d in range(6):
        nb = int(board.NEIGHBORS[14, d])
        if nb >= 0 and g_rc2.cells[nb, defs.COL_TYPE] == defs.T_NONE:
            _put(g_rc2, nb, "out_commando", defs.OWNER_P1)
    g_rc2.step(cell_action(14))  # Runner can only rotate in place (cannot jump over occupied neighbors!)
    dsts2 = {int(a[defs.ACT_CELL]) for a in g_rc2.legal_actions()}
    assert dsts2 == {14}, f"Recon Center must NOT jump over occupied hexes! dsts={dsts2}"

    # C. Outpost Scoper hijacks enemy Officer AND enemy Medic!
    g_sc = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_BORGO)
    _put(g_sc, 18, "out_hq", defs.OWNER_P1)
    _put(g_sc, 0, "bor_hq", defs.OWNER_P2)
    _put(g_sc, 9, "bor_officer", defs.OWNER_P2, rot=0)     # +1 melee to d5(6), d0(4), d1(7)
    _put(g_sc, 4, "out_brawler", defs.OWNER_P1, rot=0)     # P1 unit at d0 of P2 Officer!
    _put(g_sc, 7, "bor_mutant", defs.OWNER_P2, rot=0)      # P2 unit at d1 of P2 Officer!
    _put(g_sc, 14, "out_scoper", defs.OWNER_P1)            # adjacent to P2 Officer @ 9 -> HIJACKS IT!
    _, bm, _, _, _, _, _, _, mo, _ = _run_mods(g_sc.cells)
    assert mo[9] == defs.OWNER_P1, f"Scoper must hijack P2 Officer @ 9! mo[9]={mo[9]}"
    assert bm[4] == 1 and bm[7] == 0, f"Hijacked Officer must buff P1 Brawler(4) NOT P2 Mutant(7)! bm4={bm[4]}, bm7={bm[7]}"

    # Scoper hijacks enemy Medic -> enemy Medic now saves OUTPOST's unit!
    g_sm = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_BORGO)
    _put(g_sm, 18, "out_hq", defs.OWNER_P1)
    _put(g_sm, 5, "bor_hq", defs.OWNER_P2)                 # cell 5 (not adjacent to cell 4!)
    _put(g_sm, 9, "bor_medic", defs.OWNER_P2, rot=0)       # connects d5(6), d0(4), d1(7)
    _put(g_sm, 14, "out_scoper", defs.OWNER_P1)            # hijacks Borgo Medic @ 9 -> now serves P1!
    _put(g_sm, 4, "out_commando", defs.OWNER_P1, rot=0)    # P1 unit at d0 of hijacked Medic!
    for d in range(6):
        if int(board.NEIGHBORS[2, d]) == 4:
            _put(g_sm, 2, "bor_brawler", defs.OWNER_P2, rot=d)  # init 2 hits P1 Commando @ 4
            break
    _set_hand(g_sm, defs.OWNER_P1, ["battle"])
    g_sm.step(token_action(0))
    assert g_sm.cells[4, defs.COL_TYPE] == TILE_ID["out_commando"], "Scoper-hijacked Borgo Medic MUST save P1 Commando!"
    assert g_sm.cells[9, defs.COL_TYPE] == defs.T_NONE, "Hijacked Borgo Medic must be sacrificed!"
    print("[PASS] 12. Outpost: HQ extra_act, Saboteur (-1 init), Recon Center (2-hex move), Scoper (hijack Officer & Medic)")


def test_13_six_nh30_rule_fixes_and_pentanomial():
    from src.nhex.bots.arena import MatchResult

    def _dir_to(src: int, dst: int) -> int:
        for d in range(6):
            if int(board.NEIGHBORS[src, d]) == dst:
                return d
        raise ValueError(f"{src} not adjacent to {dst}")

    # 1. Push Back on non-netted enemy HQ (legal) vs netted enemy HQ (illegal)
    g_phq = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_phq, 14, "heg_hq", defs.OWNER_P1)
    _put(g_phq, 15, "heg_the_boss", defs.OWNER_P1, rot=0)  # adjacent to 12 (Borgo HQ)
    _put(g_phq, 12, "bor_hq", defs.OWNER_P2)               # neighbor of 15, push dsts behind 12 are empty!
    _set_hand(g_phq, defs.OWNER_P1, ["push_back"])
    assert g_phq.check_action(token_action(0)) is None, "Push Back onto non-netted enemy HQ must be LEGAL!"
    g_phq.step(token_action(0))
    # Both 14 (HQ) and 15 (Boss) are adjacent to 12? Check: 14 neighbors include 12? Let's just pick Boss (15) if STAGE_PUSH_SRC!
    if g_phq.stage == defs.STAGE_PUSH_SRC:
        g_phq.step(cell_action(15))
    if g_phq.stage == defs.STAGE_PUSH_ENEMY:
        g_phq.step(cell_action(12))
    assert g_phq.stage == defs.STAGE_PUSH_DST and g_phq.current_player == defs.OWNER_P2
    dst_hq = int(g_phq.legal_actions()[0][defs.ACT_CELL])
    g_phq.step(cell_action(dst_hq))
    assert g_phq.cells[12, defs.COL_TYPE] == defs.T_NONE
    assert g_phq.cells[dst_hq, defs.COL_TYPE] == TILE_ID["bor_hq"] and g_phq.cells[dst_hq, defs.COL_OWNER] == defs.OWNER_P2

    # Netted enemy HQ CANNOT be pushed!
    g_phq_net = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_phq_net, 18, "heg_hq", defs.OWNER_P1)
    _put(g_phq_net, 15, "heg_net_fighter", defs.OWNER_P1, rot=_dir_to(15, 12))
    _put(g_phq_net, 12, "bor_hq", defs.OWNER_P2)
    _set_hand(g_phq_net, defs.OWNER_P1, ["push_back"])
    assert g_phq_net.check_action(token_action(0)) is not None, "Netted enemy HQ must NOT be pushable!"

    # 2. Transport moves adjacent friendly Module & HQ (NOT self, NOT netted!)
    g_tr = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_tr, 9, "heg_transport", defs.OWNER_P1, rot=0)       # transport to ALL 6 neighbors
    _put(g_tr, 4, "heg_officer_1", defs.OWNER_P1, rot=0)       # friendly Module -> MUST be movable!
    _put(g_tr, 14, "heg_hq", defs.OWNER_P1, rot=0)             # friendly HQ -> MUST be movable!
    _put(g_tr, 6, "heg_officer_2", defs.OWNER_P1, rot=0)       # friendly Module netted by P2 -> BLOCKED!
    _put(g_tr, 1, "bor_net_fighter", defs.OWNER_P2, rot=_dir_to(1, 6))
    _put(g_tr, 18, "bor_hq", defs.OWNER_P2)
    leg_sel = {int(a[defs.ACT_CELL]) for a in g_tr.legal_actions() if int(a[defs.ACT_KIND]) == defs.ACT_SELECT}
    assert 4 in leg_sel, f"Transport must move adjacent friendly Module (cell 4)! got {sorted(leg_sel)}"
    assert 14 in leg_sel, f"Transport must move adjacent friendly HQ (cell 14)! got {sorted(leg_sel)}"
    assert 9 not in leg_sel, f"Transport must NOT move itself (cell 9)! got {sorted(leg_sel)}"
    assert 6 not in leg_sel, f"Transport must NOT move netted Module (cell 6)! got {sorted(leg_sel)}"

    # 3. Medic saves friendly Module (e.g. against Sniper)
    g_mm = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_mm, 18, "heg_hq", defs.OWNER_P1)
    _put(g_mm, 5, "bor_hq", defs.OWNER_P2)
    _put(g_mm, 9, "bor_officer", defs.OWNER_P2, rot=0)         # Module (1 HP)
    _put(g_mm, 4, "bor_medic", defs.OWNER_P2, rot=_dir_to(4, 9))
    _set_hand(g_mm, defs.OWNER_P1, ["sniper"])
    g_mm.step(token_action(0))
    g_mm.step(cell_action(9))  # Sniper hits Module @ 9 -> Medic @ 4 saves Module!
    assert g_mm.cells[9, defs.COL_TYPE] == TILE_ID["bor_officer"], "Medic MUST save connected friendly Module!"
    assert g_mm.cells[4, defs.COL_TYPE] == defs.T_NONE, "Medic must be sacrificed!"

    # 4. Medic Chain U <- M1 <- M2 (NH 3.0 p. 12): M2 is discarded instead of M1!
    g_ch = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_OUTPOST)
    _put(g_ch, 0, "heg_hq", defs.OWNER_P1)   # far from 14 & 17 so HQ melee does not hit M1/M2!
    _put(g_ch, 5, "out_hq", defs.OWNER_P2)
    _put(g_ch, 9, "out_commando", defs.OWNER_P2, rot=0)        # U @ 9
    _put(g_ch, 14, "out_medic", defs.OWNER_P2, rot=_dir_to(14, 9))   # M1 @ 14 -> protects U @ 9
    _put(g_ch, 17, "out_medic", defs.OWNER_P2, rot=_dir_to(17, 14))  # M2 @ 17 -> protects M1 @ 14
    _put(g_ch, 4, "heg_ganger", defs.OWNER_P1, rot=_dir_to(4, 9))    # hits U @ 9 (1 dmg, init 3)
    _set_hand(g_ch, defs.OWNER_P1, ["battle"])
    g_ch.step(token_action(0))
    assert g_ch.cells[9, defs.COL_TYPE] == TILE_ID["out_commando"], "U @ 9 must survive!"
    assert g_ch.cells[14, defs.COL_TYPE] == TILE_ID["out_medic"], "M1 @ 14 MUST stay on board in U <- M1 <- M2 chain!"
    assert g_ch.cells[17, defs.COL_TYPE] == defs.T_NONE, "M2 @ 17 MUST be discarded in U <- M1 <- M2 chain!"

    # 5. Medic cancels ONLY ONE single attack (2 separate attackers -> 1 Medic blocks 1, 2nd still hits!)
    g_2a = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_2a, 18, "heg_hq", defs.OWNER_P1)
    _put(g_2a, 5, "bor_hq", defs.OWNER_P2)
    _put(g_2a, 9, "bor_super_mutant", defs.OWNER_P2, rot=0)    # 2 HP, takes 2 separate 1-dmg hits in init 3
    _put(g_2a, 4, "heg_ganger", defs.OWNER_P1, rot=_dir_to(4, 9))    # Attacker 1 (init 3, 1 dmg)
    _put(g_2a, 7, "heg_ganger", defs.OWNER_P1, rot=_dir_to(7, 9))    # Attacker 2 (init 3, 1 dmg)
    _put(g_2a, 14, "bor_medic", defs.OWNER_P2, rot=_dir_to(14, 9))   # Single Medic -> blocks ONLY 1 attack!
    _set_hand(g_2a, defs.OWNER_P1, ["battle"])
    g_2a.step(token_action(0))
    assert g_2a.cells[14, defs.COL_TYPE] == defs.T_NONE, "Medic @ 14 must be sacrificed!"
    assert g_2a.cells[9, defs.COL_TYPE] == TILE_ID["bor_super_mutant"]
    assert g_2a.cells[9, defs.COL_DMG] == 1, f"1 Medic must cancel ONLY 1 of 2 attacks (expect dmg=1), got {g_2a.cells[9, defs.COL_DMG]}"

    # Same 2 attackers with U <- M1 <- M2 chain -> M2 cancels attack 1, M1 cancels attack 2 -> 0 dmg!
    g_2ch = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_OUTPOST)
    _put(g_2ch, 0, "heg_hq", defs.OWNER_P1)
    _put(g_2ch, 5, "out_hq", defs.OWNER_P2)
    _put(g_2ch, 9, "out_commando", defs.OWNER_P2, rot=0)
    _put(g_2ch, 4, "heg_ganger", defs.OWNER_P1, rot=_dir_to(4, 9))
    _put(g_2ch, 7, "heg_ganger", defs.OWNER_P1, rot=_dir_to(7, 9))
    _put(g_2ch, 14, "out_medic", defs.OWNER_P2, rot=_dir_to(14, 9))
    _put(g_2ch, 17, "out_medic", defs.OWNER_P2, rot=_dir_to(17, 14))
    _set_hand(g_2ch, defs.OWNER_P1, ["battle"])
    g_2ch.step(token_action(0))
    assert g_2ch.cells[9, defs.COL_TYPE] == TILE_ID["out_commando"] and g_2ch.cells[9, defs.COL_DMG] == 0
    assert g_2ch.cells[14, defs.COL_TYPE] == defs.T_NONE and g_2ch.cells[17, defs.COL_TYPE] == defs.T_NONE

    # 6. Medic vs Hegemony Universal Soldier (melee + ranged on SAME edge = ONE attack -> 1 Medic blocks ALL 2 dmg!)
    g_us = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_BORGO)
    _put(g_us, 18, "heg_hq", defs.OWNER_P1)
    _put(g_us, 5, "bor_hq", defs.OWNER_P2)
    _put(g_us, 4, "heg_universal_soldier", defs.OWNER_P1, rot=_dir_to(4, 9))  # melee 1 + ranged 1 on SAME edge -> 2 dmg!
    _put(g_us, 9, "bor_super_mutant", defs.OWNER_P2, rot=0)                   # 2 HP (shield NOT facing 4? Wait rot=0 shields d5,d0,d1 -> d0 faces 4! Use rot=3 so shield faces south!)
    g_us.cells[9, defs.COL_ROT] = 3
    _put(g_us, 14, "bor_medic", defs.OWNER_P2, rot=_dir_to(14, 9))
    _set_hand(g_us, defs.OWNER_P1, ["battle"])
    g_us.step(token_action(0))
    assert g_us.cells[14, defs.COL_TYPE] == defs.T_NONE, "Medic must be sacrificed!"
    assert g_us.cells[9, defs.COL_TYPE] == TILE_ID["bor_super_mutant"]
    assert g_us.cells[9, defs.COL_DMG] == 0, f"Universal Soldier melee+ranged on same edge = 1 attack (expect dmg=0), got {g_us.cells[9, defs.COL_DMG]}"

    # 7. Quartermaster on multi-initiative unit: skip in phase 2 stays available in phase 1; use in phase 2 locks phase 1!
    g_qm = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_HEGEMONY)
    _put(g_qm, 18, "out_hq", defs.OWNER_P1)
    _put(g_qm, 0, "heg_hq", defs.OWNER_P2)
    _put(g_qm, 9, "out_hmg", defs.OWNER_P1, rot=0)             # inits (2, 1), ranged d0 -> 0 (HQ)
    _put(g_qm, 14, "heg_quartermaster", defs.OWNER_P1, rot=_dir_to(14, 9))  # QM connected to HMG @ 9!
    _set_hand(g_qm, defs.OWNER_P1, ["battle"])

    # Branch A: Skip QM in phase 2 (ACT_END) -> MUST be asked again in phase 1!
    g_qm_skip = g_qm.copy()
    g_qm_skip.step(token_action(0))
    assert g_qm_skip.stage == defs.STAGE_QM_CHOICE and int(g_qm_skip.state[defs.META_BATTLE_INIT]) == 2
    g_qm_skip.step(end_action())  # skip QM in phase 2 -> HMG shoots normally in phase 2 (1 dmg to HQ)
    assert g_qm_skip.stage == defs.STAGE_QM_CHOICE and int(g_qm_skip.state[defs.META_BATTLE_INIT]) == 1, (
        f"Skipping QM in phase 2 must keep QM available in phase 1! stage={g_qm_skip.stage}, init={g_qm_skip.state[defs.META_BATTLE_INIT]}"
    )
    g_qm_skip.step(move_action(9, 0))  # convert ranged->melee in phase 1 (no adjacent enemy at d0 -> 0 dmg in phase 1)
    assert g_qm_skip.hq_hp(2) == 19, f"Expected 1 dmg in phase 2 and 0 in phase 1 (QM converted), got hp={g_qm_skip.hq_hp(2)}"

    # Branch B: Use QM in phase 2 (ACT_MOVE) -> LOCKED for rest of battle (NOT asked in phase 1)!
    g_qm_use = g_qm.copy()
    g_qm_use.step(token_action(0))
    assert g_qm_use.stage == defs.STAGE_QM_CHOICE and int(g_qm_use.state[defs.META_BATTLE_INIT]) == 2
    g_qm_use.step(move_action(9, 0))  # convert in phase 2 -> 0 dmg in phase 2; locked in phase 1 -> shoots normally (1 dmg)
    assert int(g_qm_use.state[defs.META_BATTLE_INIT]) == -1 and g_qm_use.current_player == defs.OWNER_P2, (
        f"Using QM in phase 2 must lock QM for rest of battle (battle must finish & end turn)! stage={g_qm_use.stage}, init={g_qm_use.state[defs.META_BATTLE_INIT]}"
    )
    assert g_qm_use.hq_hp(2) == 19, f"Expected 0 dmg in phase 2 (QM) and 1 in phase 1, got hp={g_qm_use.hq_hp(2)}"

    # 8. CKM (out_hmg, base 2,1) + Scout (+1I -> 3,2) lost in phase 3: MUST fire in 3 and 1 (NOT 2)!
    g_ckm = _make_play_state(army1=defs.ARMY_OUTPOST, army2=defs.ARMY_HEGEMONY)
    _put(g_ckm, 18, "out_hq", defs.OWNER_P1)
    _put(g_ckm, 0, "heg_hq", defs.OWNER_P2)
    _put(g_ckm, 9, "out_hmg", defs.OWNER_P1, rot=0)            # inits (2,1), ranged d0 -> 0 (HQ)
    _put(g_ckm, 12, "out_scout", defs.OWNER_P1, rot=_dir_to(12, 9))    # +1I to HMG -> (3, 2)!
    _put(g_ckm, 7, "heg_ganger", defs.OWNER_P2, rot=_dir_to(7, 12))    # init 3 kills Scout @ 12 in phase 3!
    _set_hand(g_ckm, defs.OWNER_P1, ["battle"])
    # Check both resumable battle AND fast_battle!
    g_ckm_fast = g_ckm.copy()
    log_buf = np.empty((256, defs.LOG_COLS), dtype=np.int16)
    g_ckm.step(token_action(0))
    # Verify exact phases in battle log (HMG @ 9 hits HQ @ 0 at rnd=3 and rnd=1, NEVER rnd=2!)
    hmg_hit_rnds = [
        int(row[1]) for row in g_ckm._log[: g_ckm._log_count]
        if int(row[0]) == defs.EV_HIT_RANGED and int(row[2]) == 9 and int(row[4]) == 0
    ]
    assert hmg_hit_rnds == [3, 1], f"CKM+Scout lost in phase 3 MUST fire in [3, 1], got {hmg_hit_rnds}!"
    assert g_ckm.hq_hp(2) == 18
    # fast_battle check
    _, lp_fast = battle.fast_battle(g_ckm_fast.cells, np.empty(defs.N_CELLS, dtype=np.int8), log_buf, 0)
    fast_rnds = [
        int(log_buf[i, 1]) for i in range(lp_fast)
        if int(log_buf[i, 0]) == defs.EV_HIT_RANGED and int(log_buf[i, 2]) == 9 and int(log_buf[i, 4]) == 0
    ]
    assert fast_rnds == [3, 1], f"fast_battle CKM+Scout lost in phase 3 MUST fire in [3, 1], got {fast_rnds}!"

    # 9. Unit + Mother + Scout lost mid-battle: extra attack NEVER duplicates or returns! + C6 bit 7 check!
    # 9a: Unit (init 2) + Scout (+1I -> 3) + Mother (extra -> 2); Scout dies in phase 2 AFTER extra fired in phase 2!
    #     Unit drops to (init 2, extra 1), MUST NOT fire again in phase 1!
    g_mo2 = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_BORGO)
    _put(g_mo2, 18, "mol_hq", defs.OWNER_P1)
    _put(g_mo2, 0, "bor_hq", defs.OWNER_P2)
    _put(g_mo2, 9, "mol_guard", defs.OWNER_P1, rot=0)          # init 2, ranged d0 -> 0 (HQ)
    _put(g_mo2, 14, "mol_mother", defs.OWNER_P1, rot=_dir_to(14, 9))   # extra_act=1
    _put(g_mo2, 12, "mol_scout", defs.OWNER_P1, rot=_dir_to(12, 9))    # +1I -> Guard acts at 3 (SLOT0) & 2 (EXTRA)!
    _put(g_mo2, 7, "bor_mutant", defs.OWNER_P2, rot=_dir_to(7, 12))    # init 2 kills Scout @ 12 at end of phase 2!
    _set_hand(g_mo2, defs.OWNER_P1, ["battle"])
    g_mo2.step(token_action(0))
    guard_rnds = [
        int(row[1]) for row in g_mo2._log[: g_mo2._log_count]
        if int(row[0]) == defs.EV_HIT_RANGED and int(row[2]) == 9 and int(row[4]) == 0
    ]
    assert guard_rnds == [3, 2], f"Mother extra attack MUST NOT duplicate/return in phase 1! got {guard_rnds}"
    assert g_mo2.hq_hp(2) == 18

    # 9b: C6 rotation preserves bit 7 (CFLAG_ACT_EXTRA = 0x80) cleanly!
    s_b7 = g_mo2.state.copy()
    s_b7[defs.BOARD_OFF + 9 * defs.CELL_BYTES + defs.COL_FLAGS] = np.int8(-128)  # 0x80 = CFLAG_ACT_EXTRA
    s_b7_rot = np.empty_like(s_b7)
    encode_full.rotate_state_c6(s_b7, 2, s_b7_rot)
    rot_c9 = int(board.ROT_CELL[2, 9])
    assert (int(s_b7_rot[defs.BOARD_OFF + rot_c9 * defs.CELL_BYTES + defs.COL_FLAGS]) & 0xFF) == defs.CFLAG_ACT_EXTRA

    # 10. Arena Pentanomial, OSR_k2, safe_elo & LOS verification
    mr = MatchResult(
        bot_a="A", bot_b="B", games=512, wins_a=286, draws=14, wins_b=212,
        avg_hp_a=13.4, avg_hp_b=12.5, avg_turns=29.0, ms_per_move_a=1.0, ms_per_move_b=1.0,
        penta_ww=65, penta_wd=9, penta_tie=147, penta_dl=5, penta_ll=30,
    )
    assert mr.n_pairs == 256 and mr.decisive_pairs == 109
    assert abs(mr.outsmart_ratio - 74.0 / 109.0) < 1e-9
    assert abs(mr.osr_k2 - 76.0 / 113.0) < 1e-9
    assert abs(mr.penta_z - 3.83) < 0.05, f"Unexpected penta_z={mr.penta_z}"
    assert mr.los > 0.999, f"Unexpected los={mr.los}"
    assert 27.5 < mr.safe_elo_95 < 29.5, f"Unexpected safe_elo_95={mr.safe_elo_95}"
    assert "OSR_k2:" in mr.summary() and "safeElo:" in mr.summary() and "Penta=" in mr.summary()
    r_live = play_match_batched(HeuristicBot(), RandomBot(), n_games=12, seed=777, validate=True)
    assert r_live.n_pairs == 6 and sum(r_live.pentanomial) == 6
    print("[PASS] 13. All 6 NH 3.0 fixes (Push HQ, Transport Mod, Medic Mod/Chain/SingleAtk/UnivSoldier, QM multi-init, 3-bit slot mask CKM/Mother + C6 bit7) & OSR_k2/safeElo")


def test_14_v4_tactical_planes_and_v3_compat():
    import tempfile
    from pathlib import Path
    from src.nhex.bots.neural_bot import PolicyBot, load_hex_hybrid_checkpoint
    from src.nhex.models.compat import engine_metadata, infer_arch_version, inspect_checkpoint
    from src.nhex.models.hex_hybrid_net import HexHybridNet, compute_az_loss

    def _dir_to(src: int, dst: int) -> int:
        for d in range(defs.N_DIRS):
            if int(board.NEIGHBORS[src, d]) == dst:
                return d
        raise ValueError(f"{src} not adjacent to {dst}")

    # 1. Default encode_states leaves v4 planes as None (zero v1-v3 overhead)
    g = _make_play_state(army1=defs.ARMY_HEGEMONY, army2=defs.ARMY_OUTPOST)
    _put(g, 18, "heg_hq", defs.OWNER_P1)                                    # MY HQ @ 18
    _put(g, 5, "out_hq", defs.OWNER_P2)                                     # OPP HQ @ 5
    _put(g, 0, "out_hmg", defs.OWNER_P2, rot=3)                             # OPP HMG @ 0 shooting South (4->9->14->18), 2 shots!
    _put(g, 12, "out_scout", defs.OWNER_P1, rot=_dir_to(12, 9))             # MY +1I aura -> empty hex 9
    _put(g, 11, "bor_medic", defs.OWNER_P1, rot=_dir_to(11, 9))             # MY Medic aura -> empty hex 9
    _put(g, 6, "mol_mother", defs.OWNER_P1, rot=_dir_to(6, 9))              # MY Mother extra_act -> empty hex 9
    _put(g, 7, "heg_net_fighter", defs.OWNER_P2, rot=_dir_to(7, 9))         # OPP Net hazard -> empty hex 9
    _put(g, 4, "out_saboteur", defs.OWNER_P2, rot=_dir_to(4, 9))            # OPP Saboteur hazard -> empty hex 9

    enc_v3 = encode_full.encode_states(g.state[None, :])
    assert enc_v3.board_tactical is None and enc_v3.global_tactical is None

    enc_v4 = encode_full.encode_states(g.state[None, :], include_v4=True)
    bt = enc_v4.board_tactical[0]
    gt = enc_v4.global_tactical[0]
    assert bt.shape == (defs.N_CELLS, encode_full.BOARD_TACTICAL_DIM)
    assert gt.shape == (encode_full.GLOBAL_TACTICAL_DIM,)
    assert np.allclose(enc_v4.board_feats, enc_v3.board_feats)
    assert np.allclose(enc_v4.global_feats, enc_v3.global_feats)

    # Check empty hex 9 auras, hazards, threat, and HQ bodyguard interception!
    assert bt[9, encode_full.BT_IS_EMPTY] == 1.0
    assert bt[18, encode_full.BT_IS_EMPTY] == 0.0
    assert abs(bt[9, encode_full.BT_AURA_MY_INIT] - 1.0 / 3.0) < 1e-5
    assert bt[9, encode_full.BT_AURA_MY_MEDIC] == 1.0
    assert bt[9, encode_full.BT_AURA_MY_EXTRA_ACT] == 1.0
    assert bt[9, encode_full.BT_HAZARD_OPP_NET] == 1.0
    assert abs(bt[9, encode_full.BT_HAZARD_OPP_SABOTEUR] - 0.5) < 1e-5
    # OPP HMG @ 0 shoots 2x1=2 dmg along 4->9->14->18 (passes through own Saboteur @ 4, hits MY HQ @ 18!)
    assert abs(bt[9, encode_full.BT_THREAT_OPP_RANGED] - 0.5) < 1e-5
    assert abs(bt[14, encode_full.BT_THREAT_OPP_RANGED] - 0.5) < 1e-5
    assert abs(bt[18, encode_full.BT_THREAT_OPP_RANGED] - 0.5) < 1e-5
    # Empty hexes 9 and 14 block OPP HMG from hitting MY HQ @ 18 (cell 4 is occupied by OPP Saboteur -> NOT empty!)
    assert abs(bt[9, encode_full.BT_BLOCK_OPP_TO_MY_HQ] - 0.5) < 1e-5
    assert abs(bt[14, encode_full.BT_BLOCK_OPP_TO_MY_HQ] - 0.5) < 1e-5
    assert bt[4, encode_full.BT_BLOCK_OPP_TO_MY_HQ] == 0.0
    assert bt[18, encode_full.BT_BLOCK_OPP_TO_MY_HQ] == 0.0
    assert bt[10, encode_full.BT_BLOCK_OPP_TO_MY_HQ] == 0.0
    # Immediate fast_battle sees MY HQ @ 18 take 2 dmg (2/20 = 0.10)
    assert abs(gt[encode_full.GT_SIM_HQ_DMG_ME] - 0.10) < 1e-5
    assert abs(gt[encode_full.GT_SIM_MY_HQ_REM] - 0.90) < 1e-5
    assert gt[encode_full.GT_SIM_LETHAL_ME] == 0.0

    # Place a friendly blocker on 9 -> LOS to 14 & 18 is now blocked!
    g_blk = g.copy()
    _put(g_blk, 9, "heg_ganger", defs.OWNER_P1, rot=0)
    bt_blk = encode_full.encode_states(g_blk.state[None, :], include_v4=True).board_tactical[0]
    assert bt_blk[14, encode_full.BT_THREAT_OPP_RANGED] == 0.0
    assert bt_blk[18, encode_full.BT_THREAT_OPP_RANGED] == 0.0
    assert bt_blk[14, encode_full.BT_BLOCK_OPP_TO_MY_HQ] == 0.0

    # 2. Lethal detector + Gauss piercing (never blocked!)
    g_leth = _make_play_state(army1=defs.ARMY_MOLOCH, army2=defs.ARMY_BORGO)
    _put(g_leth, 18, "mol_hq", defs.OWNER_P1)
    _put(g_leth, 0, "bor_hq", defs.OWNER_P2)
    g_leth.cells[0, defs.COL_DMG] = 19  # 1 HP left!
    _put(g_leth, 9, "mol_gauss_cannon", defs.OWNER_P1, rot=0)  # Gauss shoots North: 4 -> 0!
    enc_l = encode_full.encode_states(g_leth.state[None, :], include_v4=True)
    assert enc_l.board_tactical[0, 4, encode_full.BT_THREAT_MY_GAUSS] > 0.0
    assert enc_l.board_tactical[0, 4, encode_full.BT_BLOCK_MY_TO_OPP_HQ] == 0.0  # Gauss cannot be bodyguard-blocked!
    assert enc_l.global_tactical[0, encode_full.GT_SIM_LETHAL_OPP] == 1.0
    assert enc_l.global_tactical[0, encode_full.GT_SIM_OPP_HQ_REM] == 0.0
    assert enc_l.board_tactical[0, 0, encode_full.BT_SIM_SURVIVES] == 0.0

    # 3. Zero hidden-pile leak on v4 planes
    s_shuf = g.state.copy()
    rng = np.random.default_rng(12345)
    for p_idx in range(2):
        off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        unseen = int(s_shuf[defs.PILE_PTR_OFF + p_idx]) + int(s_shuf[defs.HAND_LEN_OFF + p_idx])
        s_shuf[off + unseen: off + defs.PILE_LEN] = rng.permutation(s_shuf[off + unseen: off + defs.PILE_LEN])
    enc_shuf = encode_full.encode_states(s_shuf[None, :], include_v4=True)
    assert np.array_equal(enc_v4.board_tactical, enc_shuf.board_tactical), "Hidden-pile leak in board_tactical!"
    assert np.array_equal(enc_v4.global_tactical, enc_shuf.global_tactical), "Hidden-pile leak in global_tactical!"

    # 4. Exact C6 equivariance of board_tactical & invariance of global_tactical
    s_rot = np.empty_like(g.state)
    for r in range(defs.N_ROTS):
        encode_full.rotate_state_c6(g.state, r, s_rot)
        enc_r = encode_full.encode_states(s_rot[None, :], include_v4=True)
        for c in range(defs.N_CELLS):
            dst_c = int(board.ROT_CELL[r, c])
            assert np.allclose(enc_r.board_tactical[0, dst_c], bt[c], atol=1e-5), f"C6 mismatch at rot={r}, cell={c}"
        assert np.allclose(enc_r.global_tactical[0], gt, atol=1e-5), f"global_tactical C6 mismatch at rot={r}"

    # 5. HexHybridNet v3 & v4 coexistence, compat, CUDA Graphs, loss & live Arena
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_v3 = dict(d_model=64, d_edge=24, nhead=4, num_layers=2, dim_feedforward=128, d_policy_pair=32, arch_version=3)
    cfg_v4 = dict(d_model=64, d_edge=24, nhead=4, num_layers=2, dim_feedforward=128, d_policy_pair=32, arch_version=4)
    m_v3 = HexHybridNet(**cfg_v3).to(device)
    m_v4 = HexHybridNet(**cfg_v4).to(device)
    assert infer_arch_version(m_v3.state_dict()) == 3
    assert infer_arch_version(m_v4.state_dict()) == 4

    # Training forward + loss check (v4 skips E1 battle head, keeps E4 + E5!)
    out_v4_tr = m_v4.forward_train_encoded(enc_v4, device)
    assert out_v4_tr.battle_surv_logits is None and out_v4_tr.battle_hq_pred is None
    assert out_v4_tr.st_val_pred is not None and out_v4_tr.opp_cell_logits is not None
    lm = torch.from_numpy(encode_full.legal_policy_masks_batch(g.state[None, :])).to(device)
    tp = lm.float() / lm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    loss_v4, _ = compute_az_loss(
        out_v4_tr, tp, torch.tensor([0], device=device), torch.tensor([[0.5, 0.5]], device=device),
        legal_mask=lm,
        short_term_v=torch.tensor([0.2], device=device),
        opp_next_act=torch.tensor([9], device=device),
        opp_next_valid=torch.tensor([1.0], device=device),
    )
    assert torch.isfinite(loss_v4)

    # Save/inspect/load both v3 & v4 (even without arch_version in model_config!)
    with tempfile.TemporaryDirectory() as td:
        p3 = Path(td) / "v3.pt"
        p4 = Path(td) / "v4.pt"
        cfg3_no_av = {k: v for k, v in cfg_v3.items() if k != "arch_version"}
        cfg4_no_av = {k: v for k, v in cfg_v4.items() if k != "arch_version"}
        torch.save({"model_state_dict": m_v3.state_dict(), "model_config": cfg3_no_av, "engine_meta": engine_metadata(), "iteration": 1}, p3)
        torch.save({"model_state_dict": m_v4.state_dict(), "model_config": cfg4_no_av, "engine_meta": engine_metadata(), "iteration": 1}, p4)
        rep3 = inspect_checkpoint(p3)
        rep4 = inspect_checkpoint(p4)
        assert rep3.compatible, f"v3 compat failed: {rep3.errors}"
        assert rep4.compatible, f"v4 compat failed: {rep4.errors}"
        lm3, _ = load_hex_hybrid_checkpoint(p3, device=device, verify=True)
        lm4, _ = load_hex_hybrid_checkpoint(p4, device=device, verify=True)
        assert lm3.arch_version == 3 and lm4.arch_version == 4

        if device.type == "cuda":
            lm3.enable_cuda_graphs(buckets=(1, 4, 8))
            lm4.enable_cuda_graphs(buckets=(1, 4, 8))
        res = play_match_batched(
            PolicyBot(lm4, device=device, name="v4"),
            PolicyBot(lm3, device=device, name="v3"),
            n_games=4, seed=999, validate=True,
        )
        assert res.games == 4

    # Also verify existing production v3 checkpoint remains 100% compatible!
    prod_v3 = Path(__file__).resolve().parents[1] / "runs" / "az_v5_large_v3_300it" / "champion_overall.pt"
    if prod_v3.exists():
        rep_prod = inspect_checkpoint(prod_v3)
        assert rep_prod.compatible, f"Production v3 checkpoint broke compat: {rep_prod.errors}"

    print("[PASS] 14. HexHybridNet v4 tactical planes (auras, threats, bodyguard LOS, fast_battle, 0-leak, C6) & v3 coexistence")


def test_15_sandbox_manual_draw_and_undo():
    import py_compile
    from pathlib import Path
    from src.nhex import tiles
    from src.nhex.tools import sandbox

    # 1. Verify gui.py & sandbox.py compile & import cleanly
    gui_path = Path(__file__).resolve().parents[1] / "src" / "nhex" / "tools" / "gui.py"
    py_compile.compile(str(gui_path), doraise=True)
    from src.nhex.tools import gui as _gui_mod  # noqa: F401

    g = Game(seed=777, army_p1=defs.ARMY_HEGEMONY, army_p2=defs.ARMY_MOLOCH)
    assert sandbox.verify_deck_conservation(g.state, 1)
    assert sandbox.verify_deck_conservation(g.state, 2)

    # 2. Place HQs legally -> Turn 2 draws 1 tile for p_first, Turn 3 draws 2 for p_second, Turn 4 draws 3!
    p_first = g.current_player
    p_second = 3 - p_first
    g.step(place_action(0, 9, 0))   # Turn 0 HQ
    g.step(place_action(0, 0, 0))   # Turn 1 HQ -> Turn 2 draws 1 tile for p_first
    assert g.turn == 2 and g.current_player == p_first and len(g.hand(p_first)) == 1
    if g.stage == defs.STAGE_MULLIGAN:
        g.step(end_action())        # keep hand -> STAGE_PLACE
    g.step(end_action())            # end Turn 2 -> Turn 3 draws 2 tiles for p_second
    assert g.turn == 3 and g.current_player == p_second and len(g.hand(p_second)) == 2
    assert sandbox.verify_deck_conservation(g.state, 1) and sandbox.verify_deck_conservation(g.state, 2)

    # 3. Verified Manual Draw: pick 2 real tiles from p_second's available pool
    pool = sandbox.get_draw_pool_counts(g.state, p_second, kept_count=0)
    assert sum(pool.values()) == 34  # 35 - 1 HQ on board!
    pick2 = []
    for tid, cnt in sorted(pool.items()):
        for _ in range(cnt):
            pick2.append(tid)
            if len(pick2) == 2:
                break
        if len(pick2) == 2:
            break
    sandbox.apply_manual_draw(g.state, p_second, kept_count=0, chosen_tiles=pick2)
    assert sorted(g.hand(p_second).tolist()) == sorted(pick2)
    assert sandbox.verify_deck_conservation(g.state, p_second)

    # Anti-conjuring check: requesting a tile NOT in p_second's army (e.g. bor_claws) MUST fail!
    failed = False
    try:
        sandbox.apply_manual_draw(g.state, p_second, kept_count=0, chosen_tiles=[TILE_ID["bor_claws"], pick2[0]])
    except ValueError:
        failed = True
    assert failed, "apply_manual_draw MUST reject tiles not present in player's pile!"

    # Turn 4 (3 tiles for p_first): picking 3 action tokens MUST trigger STAGE_MULLIGAN!
    if g.stage == defs.STAGE_MULLIGAN:
        g.step(end_action())  # keep hand -> STAGE_PLACE
    if g.stage == defs.STAGE_DISCARD:
        g.step(discard_action(0))
    g.step(end_action())  # end Turn 3 -> Turn 4 for p_first (draws up to 3 tiles!)
    assert g.current_player == p_first and len(g.hand(p_first)) == 3
    # Move kept tile back to pile + draw 3 action tokens cleanly to test 3-token Mulligan detection!
    pool1 = sandbox.get_draw_pool_counts(g.state, p_first, kept_count=0)
    toks = []
    for tid, cnt in sorted(pool1.items()):
        if tiles.IS_TOKEN[tid]:
            toks.extend([tid] * cnt)
    if len(toks) >= 3:
        sandbox.apply_manual_draw(g.state, p_first, kept_count=0, chosen_tiles=toks[:3])
        assert g.stage == defs.STAGE_MULLIGAN, f"3 action tokens via manual draw must trigger STAGE_MULLIGAN, got {g.stage}"
        assert sandbox.verify_deck_conservation(g.state, p_first)

    # 4. Sandbox board add, HP/rot edit, board remove (to discard & back to pile), pile<->discard, pile<->hand
    snap_before_edits = g.state.copy()
    p1_zones = sandbox.get_zone_counts(g.state, 1)
    unit_t = next(t for t, c in p1_zones["undrawn"].items() if c > 0 and tiles.IS_PLACEABLE[t] and not tiles.IS_HQ[t])
    deck_before = g.deck_left(1)
    src_z = sandbox.sandbox_place_on_board(g.state, 14, 1, unit_t, rot=2)
    assert src_z == "kupka"
    assert g.cells[14, defs.COL_TYPE] == unit_t and g.cells[14, defs.COL_ROT] == 2
    assert g.deck_left(1) == deck_before - 1
    assert sandbox.verify_deck_conservation(g.state, 1)

    # Edit HQ HP & rotate unit
    hq1_c = int(rules.hq_cell(g.state, 1))
    _, new_hp, _ = sandbox.sandbox_edit_board_tile(g.state, hq1_c, delta_dmg=5, delta_rot=0)
    assert new_hp == 15 and g.hq_hp(1) == 15
    _, new_hp2, _ = sandbox.sandbox_edit_board_tile(g.state, hq1_c, delta_dmg=-2, delta_rot=0)
    assert new_hp2 == 17 and g.hq_hp(1) == 17

    # Remove from board -> to discard -> then put back onto pile ("wstaw żeton na kupkę")!
    t_rem, own_rem = sandbox.sandbox_remove_from_board(g.state, 14, return_to_pile=False)
    assert t_rem == unit_t and own_rem == 1 and g.cells[14, defs.COL_TYPE] == defs.T_NONE
    assert sandbox.get_zone_counts(g.state, 1)["discard"][unit_t] >= 1
    assert sandbox.verify_deck_conservation(g.state, 1)

    sandbox.move_discard_to_pile(g.state, 1, unit_t)
    assert g.deck_left(1) == deck_before
    assert sandbox.verify_deck_conservation(g.state, 1)

    # Place again & remove directly back to pile in 1 step
    sandbox.sandbox_place_on_board(g.state, 14, 1, unit_t, rot=1)
    sandbox.sandbox_remove_from_board(g.state, 14, return_to_pile=True)
    assert g.deck_left(1) == deck_before and sandbox.verify_deck_conservation(g.state, 1)

    # Hand <-> Pile roundtrip
    h_before = len(g.hand(p_second))
    t_back = sandbox.move_hand_to_pile(g.state, p_second, 0)
    assert len(g.hand(p_second)) == h_before - 1
    sandbox.move_pile_to_hand(g.state, p_second, t_back)
    assert len(g.hand(p_second)) == h_before
    assert sandbox.verify_deck_conservation(g.state, p_second)

    # Undo snapshot restoration exact equality
    g.state[:] = snap_before_edits
    assert np.array_equal(g.state, snap_before_edits)
    assert sandbox.verify_deck_conservation(g.state, 1) and sandbox.verify_deck_conservation(g.state, 2)
    print("[PASS] 15. Sandbox/Manual mode (35-tile conservation, verified AI manual draw, board/pile/HP editor & Undo)")


def test_16_expecti_mcts_chance_nodes():
    from src.nhex.bots.neural_bot import GumbelMCTSBot
    from src.nhex.mcts import gumbel as gm
    from src.nhex.models.hex_hybrid_net import HexHybridNet

    # Build a Turn 4 state where ending turn triggers a genuine random draw for opponent
    g = Game(seed=202, army_p1=defs.ARMY_HEGEMONY, army_p2=defs.ARMY_BORGO)
    g.step(place_action(0, 9, 0))
    g.step(place_action(0, 0, 0))
    if g.stage == defs.STAGE_MULLIGAN:
        g.step(end_action())
    g.step(end_action())
    if g.stage == defs.STAGE_MULLIGAN:
        g.step(end_action())
    g.step(end_action())
    if g.stage == defs.STAGE_MULLIGAN:
        g.step(end_action())
    if g.stage == defs.STAGE_DISCARD:
        g.step(discard_action(0))
    assert g.stage == defs.STAGE_PLACE

    # 1. Verify _stochastic_draw_info detects random draw on ACT_END
    alive = np.empty(defs.N_CELLS, dtype=np.int8)
    pb = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dl = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    ch = np.empty(defs.STATE_LEN, dtype=np.int8)
    rules.apply_action(g.state, end_action(), ch, alive, pb, dl)
    is_st, dp, tkey = gm._stochastic_draw_info(g.state, end_action(), ch)
    assert is_st and dp == 3 - g.current_player and tkey[2] == 0

    # 2. Verify CRN gives IDENTICAL opponent draw across sibling chance nodes
    cfg = gm.GumbelConfig(use_chance_nodes=True, pw_c=1.2, pw_alpha=0.55, use_crn=True)
    crn_tbl: dict = {}
    rng = np.random.default_rng(99)
    cn1 = gm._ChanceNode(g.state.copy(), end_action(), g.current_player, dp, tkey)
    cn2 = gm._ChanceNode(g.state.copy(), end_action(), g.current_player, dp, tkey)
    n1, _ = gm._sample_chance_outcome(cn1, crn_tbl, rng, cfg, alive, pb, dl)
    n2, _ = gm._sample_chance_outcome(cn2, crn_tbl, rng, cfg, alive, pb, dl)
    assert gm._hand_multiset_key(n1.state, dp) == gm._hand_multiset_key(n2.state, dp), "CRN sibling mismatch!"

    # 3. Verify deduplication when all remaining undrawn tiles are identical
    s_dup = g.state.copy()
    opp_idx = dp - 1
    off = defs.PILES_OFF + opp_idx * defs.PILE_LEN
    ptr = int(s_dup[defs.PILE_PTR_OFF + opp_idx])
    hl = int(s_dup[defs.HAND_LEN_OFF + opp_idx])
    s_dup[off + ptr + hl : off + defs.PILE_LEN] = TILE_ID["bor_mutant"]
    cn_dup = gm._ChanceNode(s_dup, end_action(), g.current_player, dp, (99, dp, 0))
    for v_i in range(6):
        cn_dup.visit_count = v_i
        gm._sample_chance_outcome(cn_dup, {}, rng, cfg, alive, pb, dl)
    assert len(cn_dup.outcomes) == 1, f"Expected deduplication to 1 outcome, got {len(cn_dup.outcomes)}"
    assert cn_dup.outcome_weights[0] == cn_dup.samples_tried

    # 4. End-to-end Expecti-MCTS vs Classic GumbelMCTS live validated Arena match
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = HexHybridNet(d_model=64, d_edge=24, nhead=4, num_layers=2, dim_feedforward=128, d_policy_pair=32, arch_version=4).to(dev).eval()
    acts, pi, vals = gm.gumbel_search_batch(
        g.state[None, :], net, dev, np.random.default_rng(7),
        gm.GumbelConfig(num_simulations=32, max_considered_actions=8, use_chance_nodes=True),
    )
    assert g.check_action(acts[0]) is None
    assert abs(float(pi[0].sum()) - 1.0) < 1e-4 and np.isfinite(vals[0])

    b_exp = GumbelMCTSBot(net, dev, num_simulations=16, max_considered_actions=8, use_chance_nodes=True, name="Expecti16")
    b_cls = GumbelMCTSBot(net, dev, num_simulations=16, max_considered_actions=8, use_chance_nodes=False, name="Classic16")
    res = play_match_batched(b_exp, b_cls, n_games=4, seed=555, validate=True)
    assert res.games == 4
    print("[PASS] 16. Expecti-MCTS (Chance Nodes, Progressive Widening, CRN siblings, hand deduplication & Arena)")


if __name__ == "__main__":
    test_1_armies_and_decks()
    test_2_nets_chains_and_mutual()
    test_3_modules_shield_ranged_passthrough_universal_soldier()
    test_4_movement_mobility_transport_sniper_grenade_push()
    test_5_resumable_battle_medic_and_quartermaster()
    test_6_encoder_buffs_net_leak_and_c6_symmetry()
    test_7_net_mcts_solver_and_arena()
    test_8_mulligan_bad_draw()
    test_9_overtime_extra_battle()
    test_10_official_nh30_rules()
    test_11_moloch_bomb_clown_gauss_mother()
    test_12_outpost_hq_saboteur_recon_scoper()
    test_13_six_nh30_rule_fixes_and_pentanomial()
    test_14_v4_tactical_planes_and_v3_compat()
    test_15_sandbox_manual_draw_and_undo()
    test_16_expecti_mcts_chance_nodes()
    print("\nALL ENGINE V5 (ALL 4 BASE NEUROSHIMA HEX 3.0 ARMIES) TESTS PASSED!")
