import math
import time

import numpy as np
import torch

from src.nhex import defs
from src.nhex.encode import full as encode_full
from src.nhex.engine import rules, state as est
from src.nhex.game import Game, place_action
from src.nhex.models.hex_hybrid_net import HexHybridNet, compute_az_loss
from src.nhex.tiles import T_BATTLE, TILE_ID


def test_action_policy_roundtrip_and_masks():
    act = np.empty(defs.ACTION_LEN, dtype=np.int8)
    for idx in range(encode_full.POLICY_SIZE):
        encode_full.policy_idx_to_action(idx, act)
        assert encode_full.action_to_policy_idx(act) == idx

    # Verify legal_policy_mask matches rules.legal_actions across 20 random games
    actions_buf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    mask_out = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)

    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        g = Game(seed=seed)
        while not g.done:
            n = encode_full.legal_policy_mask(g.state, actions_buf, mask_out)
            acts = g.legal_actions()
            assert n == len(acts)
            assert int(mask_out.sum()) == n
            for k in range(n):
                idx = encode_full.action_to_policy_idx(acts[k])
                assert mask_out[idx]
            g.step(acts[int(rng.integers(n))].copy())


def test_hypergeom_draw_probabilities():
    # Deck of 10 cards, 2 copies of battle, drawing 3 cards:
    # P(>=1) = 1 - (8/10)*(7/9)*(6/8) = 1 - 7/15 = 8/15
    p = encode_full._hypergeom_at_least_one(10, 2, 3)
    assert math.isclose(p, 8.0 / 15.0, rel_tol=1e-6)
    # Guaranteed draw when copies > total - draw
    assert encode_full._hypergeom_at_least_one(5, 3, 3) == 1.0
    # Empty deck or 0 copies
    assert encode_full._hypergeom_at_least_one(0, 0, 3) == 0.0
    assert encode_full._hypergeom_at_least_one(10, 0, 3) == 0.0


def test_canonical_player_symmetry():
    g = Game(seed=7)
    g.step(place_action(0, 4, 0))
    g.step(place_action(0, 9, 0))
    # Advance a few random actions
    rng = np.random.default_rng(7)
    for _ in range(8):
        g.step(g.random_action(rng))

    s1 = g.state.copy()
    # Swap P1 <-> P2 everywhere in s2
    s2 = s1.copy()
    s2[defs.META_PLAYER] = 3 - s1[defs.META_PLAYER]
    for c in range(defs.N_CELLS):
        o = s1[defs.BOARD_OFF + c * defs.CELL_BYTES + defs.COL_OWNER]
        if o > 0:
            s2[defs.BOARD_OFF + c * defs.CELL_BYTES + defs.COL_OWNER] = 3 - o

    p1_off = defs.PILES_OFF
    p2_off = defs.PILES_OFF + defs.PILE_LEN
    s2[p1_off: p1_off + defs.PILE_LEN] = s1[p2_off: p2_off + defs.PILE_LEN]
    s2[p2_off: p2_off + defs.PILE_LEN] = s1[p1_off: p1_off + defs.PILE_LEN]
    s2[defs.PILE_PTR_OFF], s2[defs.PILE_PTR_OFF + 1] = s1[defs.PILE_PTR_OFF + 1], s1[defs.PILE_PTR_OFF]
    s2[defs.HAND_LEN_OFF], s2[defs.HAND_LEN_OFF + 1] = s1[defs.HAND_LEN_OFF + 1], s1[defs.HAND_LEN_OFF]

    e1 = encode_full.encode_states(s1)
    e2 = encode_full.encode_states(s2)
    for f1, f2 in zip(e1, e2):
        if f1 is not None and f2 is not None:
            np.testing.assert_allclose(f1, f2, atol=1e-6)


def test_hand_equivariance_and_deck_invariance():
    torch.manual_seed(0)
    model = HexHybridNet(d_model=64, d_edge=32, nhead=8, num_layers=3, dim_feedforward=128, dropout=0.0)
    model.eval()

    # Build a mid-game state where both players have 3 distinct tiles in hand
    g = Game(seed=42)
    g.step(place_action(0, 4, 0))
    g.step(place_action(0, 9, 0))
    rng = np.random.default_rng(42)
    for _ in range(10):
        g.step(g.random_action(rng))
        if len(g.hand(g.current_player)) >= 2 and len(g.hand(3 - g.current_player)) >= 2:
            break

    s_orig = g.state.copy()
    me = g.current_player
    opp = 3 - me

    # 1. Swap slots 0 and 1 in MY hand -> policy logits for slots 0 & 1 must swap identically,
    #    while WDL, HQ HP, and ACT_END remain invariant!
    s_swap_my = s_orig.copy()
    me_idx = me - 1
    me_base = defs.PILES_OFF + me_idx * defs.PILE_LEN + int(s_orig[defs.PILE_PTR_OFF + me_idx])
    s_swap_my[me_base], s_swap_my[me_base + 1] = s_swap_my[me_base + 1], s_swap_my[me_base]

    # 2. Swap slots 0 and 1 in OPP hand -> ALL outputs must be 100% invariant!
    s_swap_opp = s_orig.copy()
    opp_idx = opp - 1
    opp_base = defs.PILES_OFF + opp_idx * defs.PILE_LEN + int(s_orig[defs.PILE_PTR_OFF + opp_idx])
    s_swap_opp[opp_base], s_swap_opp[opp_base + 1] = s_swap_opp[opp_base + 1], s_swap_opp[opp_base]

    # 3. Reshuffle opponent's undrawn deck -> ALL outputs must be 100% invariant!
    s_shuf_deck = s_orig.copy()
    est.determinize_for(s_shuf_deck, me, 9999)

    batch_states = np.stack([s_orig, s_swap_my, s_swap_opp, s_shuf_deck], axis=0)
    with torch.no_grad():
        out = model.forward_encoded(encode_full.encode_states(batch_states), torch.device("cpu"))

    pol = out.policy_logits.numpy()
    wdl = out.wdl_logits.numpy()
    hq = out.hq_hp_pred.numpy()

    # Invariance for opp hand swap and deck reshuffle
    for idx in (2, 3):
        np.testing.assert_allclose(pol[0], pol[idx], atol=1e-5)
        np.testing.assert_allclose(wdl[0], wdl[idx], atol=1e-5)
        np.testing.assert_allclose(hq[0], hq[idx], atol=1e-5)

    # Exact equivariance for my hand swap (0 <-> 1)
    np.testing.assert_allclose(wdl[0], wdl[1], atol=1e-5)
    np.testing.assert_allclose(hq[0], hq[1], atol=1e-5)
    assert math.isclose(pol[0, encode_full.POL_END_IDX], pol[1, encode_full.POL_END_IDX], abs_tol=1e-5)
    # Discard & token logits swapped 0 <-> 1
    assert math.isclose(pol[0, 0], pol[1, 1], abs_tol=1e-5)
    assert math.isclose(pol[0, 1], pol[1, 0], abs_tol=1e-5)
    assert math.isclose(pol[0, 3], pol[1, 4], abs_tol=1e-5)
    assert math.isclose(pol[0, 4], pol[1, 3], abs_tol=1e-5)
    # Place logits (19 * 6 = 114 per hand slot) swapped 0 <-> 1
    p0_off = encode_full.POL_PLACE_OFF
    p1_off = p0_off + defs.N_CELLS * defs.N_ROTS
    p2_off = p1_off + defs.N_CELLS * defs.N_ROTS
    np.testing.assert_allclose(pol[0, p0_off:p1_off], pol[1, p1_off:p2_off], atol=1e-5)
    np.testing.assert_allclose(pol[0, p1_off:p2_off], pol[1, p0_off:p1_off], atol=1e-5)


def test_edge_cases_empty_decks_and_training_step():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HexHybridNet(d_model=128, d_edge=48, nhead=8, num_layers=4, dim_feedforward=256).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[HexHybridNet] trainable parameters: {n_params:,}")

    # Collect diverse states: setup, mid-game, AND synthetic empty-deck + empty-hand states
    states = []
    g = Game(seed=101)
    states.append(g.state.copy())  # setup turn 0
    rng = np.random.default_rng(101)
    while not g.done and len(states) < 12:
        g.step(g.random_action(rng))
        if not g.done:
            states.append(g.state.copy())

    # Synthetic extreme edge case: both decks completely empty, opponent hand empty
    s_edge = states[-1].copy()
    s_edge[defs.PILE_PTR_OFF] = defs.PILE_LEN - 1
    s_edge[defs.HAND_LEN_OFF] = 1
    s_edge[defs.PILE_PTR_OFF + 1] = defs.PILE_LEN
    s_edge[defs.HAND_LEN_OFF + 1] = 0
    states.append(s_edge)

    states_np = np.stack(states, axis=0)
    masks_np = encode_full.legal_policy_masks_batch(states_np)
    # Ensure every state has >=1 legal action (set legal on s_edge if needed)
    valid_rows = masks_np.any(axis=1)
    states_np = states_np[valid_rows]
    masks_np = masks_np[valid_rows]

    # Forward + backward + AMP check
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    encoded = encode_full.encode_states(states_np)
    legal_mask_t = torch.from_numpy(masks_np).to(device)

    # Uniform target policy over legal actions
    target_pol = legal_mask_t.float()
    target_pol = target_pol / target_pol.sum(dim=-1, keepdim=True)
    target_wdl = torch.zeros(len(states_np), dtype=torch.long, device=device)
    target_hq = torch.full((len(states_np), 2), 0.75, dtype=torch.float32, device=device)

    model.train()
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.forward_encoded(encoded, device)
        loss, metrics = compute_az_loss(out, target_pol, target_wdl, target_hq, legal_mask=legal_mask_t)

    assert torch.isfinite(loss), f"non-finite loss: {metrics}"
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"unused parameter (no grad): {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"

    # Verify infer_states helper
    pol_np, val_np, wdl_np, hq_np = model.infer_states(states_np, device=device)
    assert pol_np.shape == (len(states_np), encode_full.POLICY_SIZE)
    assert val_np.shape == (len(states_np),)
    assert wdl_np.shape == (len(states_np), 3)
    assert hq_np.shape == (len(states_np), 2)
    assert np.all(np.isfinite(pol_np)) and np.all(np.isfinite(val_np))
    assert np.allclose(wdl_np.sum(axis=-1), 1.0, atol=1e-5)

    # Quick GPU inference throughput benchmark for MCTS planning
    if device.type == "cuda":
        print("\n[benchmark] HexHybridNet end-to-end infer_states (Numba encode + BF16 GPU forward):")
        # Build 256 realistic mid-game states
        bench_states = np.repeat(states_np[:1], 256, axis=0)
        for bs in (1, 16, 64, 128, 256):
            sub = bench_states[:bs]
            for _ in range(10):
                model.infer_states(sub, device=device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 50
            for _ in range(iters):
                model.infer_states(sub, device=device)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
            print(f"  batch={bs:3d} -> {dt_ms:6.2f} ms/call ({bs / (dt_ms / 1000.0):8,.0f} states/s)")


def run_tests():
    test_action_policy_roundtrip_and_masks()
    test_hypergeom_draw_probabilities()
    test_canonical_player_symmetry()
    test_hand_equivariance_and_deck_invariance()
    test_edge_cases_empty_decks_and_training_step()
    print("success for test_full_model.py")


if __name__ == "__main__":
    run_tests()
