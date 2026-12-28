import numpy as np
import torch

from src.nhex import defs
from src.nhex.bots import (
    EndgameSolverWrapper,
    GumbelMCTSBot,
    PolicyBot,
    RandomBot,
    Value1PlyBot,
    play_game,
    play_match_batched,
)
from src.nhex.encode import full as encode_full
from src.nhex.engine import battle, rules
from src.nhex.game import Game, place_action
from src.nhex.mcts import GumbelConfig, can_solve_endgame, gumbel_search_batch, solve_endgame
from src.nhex.mcts.gumbel import _Node, _backup_path
from src.nhex.models.hex_hybrid_net import HexHybridNet
from src.nhex.tiles import HP, T_HQ, TILE_ID
from src.nhex.train.selfplay_az import ReplayBuffer, generate_selfplay_games, train_on_buffer


def test_endgame_solver_finds_exact_win():
    g = Game(seed=5)
    p1 = g.current_player
    p2 = 3 - p1
    g.step(place_action(0, 4, 0))
    g.step(place_action(0, 9, 0))

    assert not can_solve_endgame(g.state)

    # Set up PHASE_FINAL with final_left == 1 (p1's final turn before Final Battle)
    # p1 HQ at cell 4 (19 HP), p2 HQ at cell 9 (20 HP) -> currently p1 is LOSING!
    # Give p1 an assassin (init 3) in hand: placing it at cell 7 rot 4 (hits cell 9) or cell 12 rot 5
    # deals 1 dmg to p2 HQ (making 19 vs 19 draw), wait -> give p1 a railgun (piercing 2 dmg)
    # so placing it aimed at cell 9 makes p1 WIN (18 vs 17 after HQs trade 1 dmg each)!
    g.cells[4, defs.COL_DMG] = 1
    g.state[defs.META_PHASE] = defs.PHASE_FINAL
    g.state[defs.META_FINAL_LEFT] = 1
    g.state[defs.META_PLAYER] = p1
    g.state[defs.META_STAGE] = defs.STAGE_PLACE
    g.state[defs.META_PLACEMENTS_LEFT] = 1

    p1_idx = p1 - 1
    p1_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    g.state[defs.PILE_PTR_OFF + p1_idx] = defs.PILE_LEN - 1
    g.state[defs.HAND_LEN_OFF + p1_idx] = 1
    g.state[p1_off + defs.PILE_LEN - 1] = TILE_ID["railgun"]

    assert can_solve_endgame(g.state)
    solved, act, score, nodes = solve_endgame(g.state, max_nodes=20_000)
    assert solved and act is not None and nodes > 0
    assert score > 900.0, f"Expected winning score >900, got {score}"

    # Verify playing the solved action actually wins the game!
    g.step(act, validate=True)
    assert g.done and g.winner == p1


def test_backup_path_multi_action_turn_sign():
    # Verify value does NOT flip when parent and child have the SAME player,
    # and DOES flip when parent and child have DIFFERENT players!
    s_p1 = np.zeros(defs.STATE_LEN, dtype=np.int8)
    s_p1[defs.META_PLAYER] = defs.OWNER_P1
    s_p2 = np.zeros(defs.STATE_LEN, dtype=np.int8)
    s_p2[defs.META_PLAYER] = defs.OWNER_P2

    n0 = _Node(s_p1, 0.0)
    n1 = _Node(s_p1, 0.0)
    n2 = _Node(s_p2, 0.0)
    for n in (n0, n1, n2):
        n.child_visits = np.zeros(2, dtype=np.int32)
        n.child_value_sum = np.zeros(2, dtype=np.float64)

    # Leaf is P2 with value +0.8 from P2's view -> -0.8 for P1 nodes n1 and n0!
    _backup_path([(n0, 0), (n1, 1)], leaf_value=0.8, leaf_player=defs.OWNER_P2)
    assert np.isclose(n1.child_value_sum[1], -0.8)
    assert np.isclose(n0.child_value_sum[0], -0.8)


def test_gumbel_mcts_and_neural_bots():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HexHybridNet(d_model=64, d_edge=32, nhead=8, num_layers=2, dim_feedforward=128).to(device)
    model.eval()
    rng = np.random.default_rng(7)

    # Test batched Gumbel search on 4 diverse states
    states = []
    for seed in range(1, 5):
        g = Game(seed=seed)
        for _ in range(seed * 3):
            if not g.done:
                g.step(g.random_action(rng))
        states.append(g.state.copy())
    states_np = np.stack(states, axis=0)
    masks_np = encode_full.legal_policy_masks_batch(states_np)

    cfg = GumbelConfig(num_simulations=12, max_considered_actions=8, add_gumbel_noise=True)
    acts, pi, vals = gumbel_search_batch(states_np, model, device, rng, cfg=cfg)

    assert acts.shape == (4, defs.ACTION_LEN)
    assert pi.shape == (4, encode_full.POLICY_SIZE)
    assert vals.shape == (4,)
    for i in range(4):
        assert rules.check_action(states_np[i], acts[i]) == rules.ERR_OK
        assert np.isclose(pi[i].sum(), 1.0, atol=1e-5)
        assert np.all(pi[i][~masks_np[i]] == 0.0)

    # Play one full game with each NeuralBot wrapper + EndgameSolverWrapper
    for bot in (
        PolicyBot(model, device=device),
        Value1PlyBot(model, device=device),
        GumbelMCTSBot(model, device=device, num_simulations=8, max_considered_actions=6),
        EndgameSolverWrapper(
            GumbelMCTSBot(model, device=device, num_simulations=8, max_considered_actions=6, num_determinizations=2)
        ),
    ):
        w, _, _, _, _, _, _, _ = play_game(bot, RandomBot(), 123, rng, validate=True)
        assert w in (defs.OWNER_P1, defs.OWNER_P2, defs.WINNER_DRAW)


def test_c6_symmetry_exact_invariance():
    rng = np.random.default_rng(77)
    g = Game(seed=77)
    for _ in range(16):
        if not g.done:
            g.step(g.random_action(rng))

    s = g.state.copy()
    acts_buf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    orig_mask = np.empty(encode_full.POLICY_SIZE, dtype=np.bool_)
    n_legal = encode_full.legal_policy_mask(s, acts_buf, orig_mask)
    orig_pol = orig_mask.astype(np.float32) / max(1, n_legal)

    # Battle result on original board
    alive = np.empty(defs.N_CELLS, dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    orig_cells = s[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES).copy()
    orig_score, _ = battle.battle(orig_cells, alive, dummy_log, 0)

    out_s = np.empty_like(s)
    out_p = np.empty_like(orig_pol)
    out_m = np.empty_like(orig_mask)
    check_m = np.empty_like(orig_mask)

    for r in range(defs.N_ROTS):
        encode_full.rotate_state_c6(s, r, out_s)
        encode_full.rotate_policy_and_mask_c6(s, orig_pol, orig_mask, r, out_p, out_m)
        encode_full.legal_policy_mask(out_s, acts_buf, check_m)

        # Rotated mask must match exact legal actions on rotated state!
        np.testing.assert_array_equal(out_m, check_m)
        assert np.isclose(out_p.sum(), 1.0, atol=1e-6)
        assert np.all(out_p[~check_m] == 0.0)

        # Single-action rotation helper must land on legal rotated slot
        for k in range(n_legal):
            a_idx = encode_full.action_to_policy_idx(acts_buf[k]) if r == 0 else None
            if r == 0:
                assert check_m[a_idx]
        first_legal_orig = int(np.flatnonzero(orig_mask)[0])
        rot_a_idx = encode_full.rotate_action_idx_c6(s, first_legal_orig, r)
        assert check_m[rot_a_idx]

        # Battle outcome must be 100% invariant under C6 rotation!
        rot_cells = out_s[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES).copy()
        rot_score, _ = battle.battle(rot_cells, alive, dummy_log, 0)
        assert np.isclose(orig_score, rot_score, atol=1e-6)


def test_cuda_graphs_and_inplace_weight_reload():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    model = HexHybridNet().to(device)
    model.eval()

    rng = np.random.default_rng(12)
    states = []
    for seed in range(1, 9):
        g = Game(seed=seed)
        for _ in range(10):
            g.step(g.random_action(rng))
        states.append(g.state.copy())
    states_np = np.stack(states, axis=0)

    # Eager baseline
    pol_eager, val_eager = model.infer_mcts(states_np, device=device)

    # Enable CUDA Graphs
    model.enable_cuda_graphs(buckets=(1, 8, 16))
    pol_cg, val_cg = model.infer_mcts(states_np, device=device)
    np.testing.assert_allclose(pol_eager, pol_cg, atol=2e-2)
    np.testing.assert_allclose(val_eager, val_cg, atol=2e-2)

    # Mutate weights in-place via load_state_dict -> CUDA Graph must reflect NEW weights!
    model2 = HexHybridNet().to(device)
    model.load_state_dict(model2.state_dict())
    pol_cg_new, val_cg_new = model.infer_mcts(states_np, device=device)
    pol_ref_new, val_ref_new = model2.infer_mcts(states_np, device=device)
    np.testing.assert_allclose(pol_cg_new, pol_ref_new, atol=2e-2)
    np.testing.assert_allclose(val_cg_new, val_ref_new, atol=2e-2)
    assert not np.allclose(pol_cg, pol_cg_new, atol=1e-2)


def test_mini_selfplay_and_train_step():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HexHybridNet(d_model=64, d_edge=32, nhead=8, num_layers=2, dim_feedforward=128).to(device)
    buf = ReplayBuffer(capacity=2000)
    full_cfg = GumbelConfig(num_simulations=8, max_considered_actions=6, add_gumbel_noise=True)
    fast_cfg = GumbelConfig(num_simulations=4, max_considered_actions=4, add_gumbel_noise=True)

    sp = generate_selfplay_games(
        model, device, buf, n_games=4, parallel_games=4,
        full_cfg=full_cfg, fast_cfg=fast_cfg, full_search_prob=0.5, seed=1,
    )
    assert sp["games"] == 4
    assert buf.size > 40

    # Batched Arena smoke test
    res = play_match_batched(
        EndgameSolverWrapper(GumbelMCTSBot(model, device=device, num_simulations=6, max_considered_actions=4)),
        RandomBot(),
        n_games=4,
        seed=55,
        validate=True,
    )
    assert res.games == 4

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    tr = train_on_buffer(
        model, opt, buf, device, steps=3, batch_size=16,
        rng=np.random.default_rng(2), use_amp=use_amp, amp_dtype=amp_dtype, scaler=None,
        use_c6_aug=True,
    )
    assert np.isfinite(tr["loss"])


def run_tests():
    test_endgame_solver_finds_exact_win()
    test_backup_path_multi_action_turn_sign()
    test_c6_symmetry_exact_invariance()
    test_cuda_graphs_and_inplace_weight_reload()
    test_gumbel_mcts_and_neural_bots()
    test_mini_selfplay_and_train_step()
    print("success for test_az_stack.py")


if __name__ == "__main__":
    run_tests()
