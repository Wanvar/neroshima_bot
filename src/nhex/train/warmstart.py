"""
nhex.train.warmstart: generate Checkpoint 0 by distilling SearchBot games into
compact HexHybridNet (~600k params) with C6 rotational data augmentation and
soft legal-action label smoothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange

from .. import defs
from ..bots.arena import play_match_batched
from ..bots.heuristic_bot import HeuristicBot, SearchBot, _choose_beam_action
from ..bots.neural_bot import (
    EndgameSolverWrapper,
    GumbelMCTSBot,
    PolicyBot,
    Value1PlyBot,
)
from ..bots.random_bot import RandomBot
from ..encode import full as encode_full
from ..engine import rng as erng, rules, state as est
from ..models.compat import engine_metadata
from ..models.hex_hybrid_net import HexHybridNet, MODEL_PRESETS, compute_az_loss, get_model_preset
from .aux_targets import augment_batch_c6_with_aux, compute_battle_aux_batch
from .shards import load_shards_concat

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_FORMAT = "warmstart_searchbot_v5"
MAX_STEPS_PER_GAME = 420


@njit(cache=True, nogil=True, parallel=True)
def _generate_searchbot_games_jit(n_games: int, seed: int):
    states_buf = np.empty((n_games, MAX_STEPS_PER_GAME, defs.STATE_LEN), dtype=np.int8)
    actions_buf = np.empty((n_games, MAX_STEPS_PER_GAME), dtype=np.int16)
    wdl_buf = np.empty((n_games, MAX_STEPS_PER_GAME), dtype=np.int8)
    hq_buf = np.empty((n_games, MAX_STEPS_PER_GAME, 2), dtype=np.float32)
    lengths = np.zeros(n_games, dtype=np.int32)

    base_seed = np.uint64(seed)

    for g in prange(n_games):
        s_rng = np.empty(1, dtype=np.uint64)
        erng.init(s_rng, base_seed ^ (np.uint64(g + 1) * np.uint64(0x9E3779B97F4A7C15)))

        n_pairs = defs.N_ARMIES * defs.N_ARMIES
        pair_idx = g % n_pairs
        a1 = pair_idx // defs.N_ARMIES
        a2 = pair_idx % defs.N_ARMIES
        bucket = (g // n_pairs) % 20
        if bucket < 10:
            d1, b1, d2, b2 = 2, 10, 2, 10
        elif bucket < 17:
            if ((g // n_pairs) & 1) == 0:
                d1, b1, d2, b2 = 3, 8, 2, 10
            else:
                d1, b1, d2, b2 = 2, 10, 3, 8
        else:
            if ((g // n_pairs) & 1) == 0:
                d1, b1, d2, b2 = 2, 10, 1, 1
            else:
                d1, b1, d2, b2 = 1, 1, 2, 10

        state = np.zeros(defs.STATE_LEN, dtype=np.int8)
        game_seed = int(erng.next_u64(s_rng) & np.uint64(0x7FFFFFFF))
        est.new_game_armies(state, game_seed, a1, a2)

        alive = np.empty(defs.N_CELLS, dtype=np.int8)
        prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
        dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
        act_out = np.empty(defs.ACTION_LEN, dtype=np.int8)
        players_seq = np.empty(MAX_STEPS_PER_GAME, dtype=np.int8)

        step = 0
        while state[defs.META_DONE] == 0 and step < MAX_STEPS_PER_GAME:
            cur = int(state[defs.META_PLAYER])
            move_seed = int(erng.next_u64(s_rng) & np.uint64(0x7FFFFFFF))
            if cur == defs.OWNER_P1:
                _choose_beam_action(state, d1, b1, move_seed, 0.15, act_out)
            else:
                _choose_beam_action(state, d2, b2, move_seed, 0.15, act_out)

            for k in range(defs.STATE_LEN):
                states_buf[g, step, k] = state[k]
            actions_buf[g, step] = encode_full.action_to_policy_idx(act_out)
            players_seq[step] = cur
            step += 1

            rules.step_action(state, act_out, alive, prebattle, dummy_log, 0)

        if state[defs.META_DONE] == 0:
            lengths[g] = 0
            continue

        winner = int(state[defs.META_WINNER])
        hp1 = float(rules.hq_hp(state, defs.OWNER_P1)) / 20.0
        hp2 = float(rules.hq_hp(state, defs.OWNER_P2)) / 20.0

        for t in range(step):
            p = int(players_seq[t])
            if winner == defs.WINNER_DRAW:
                wdl_buf[g, t] = 1
            elif winner == p:
                wdl_buf[g, t] = 0
            else:
                wdl_buf[g, t] = 2

            if p == defs.OWNER_P1:
                hq_buf[g, t, 0] = hp1
                hq_buf[g, t, 1] = hp2
            else:
                hq_buf[g, t, 0] = hp2
                hq_buf[g, t, 1] = hp1

        lengths[g] = step

    return states_buf, actions_buf, wdl_buf, hq_buf, lengths


@njit(cache=True, nogil=True, parallel=True)
def _augment_supervised_c6_jit(states, action_idxs, rot_steps, out_states, out_actions, out_masks):
    n = states.shape[0]
    for i in prange(n):
        r = int(rot_steps[i])
        encode_full.rotate_state_c6(states[i], r, out_states[i])
        out_actions[i] = encode_full.rotate_action_idx_c6(states[i], int(action_idxs[i]), r)
        actions_buf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
        encode_full.legal_policy_mask(out_states[i], actions_buf, out_masks[i])


def ensure_warmstart_dataset(
    data_dir: str | Path,
    n_games: int = 3000,
    seed: int = 42,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    path = Path(data_dir)
    meta_file = path / "meta.json"
    if not force and meta_file.exists() and (path / "states.npy").exists():
        with meta_file.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if (
            meta.get("format") == DATASET_FORMAT
            and meta.get("layout_version") == defs.LAYOUT_VERSION
            and meta.get("n_games") == n_games
            and meta.get("seed") == seed
        ):
            states = np.load(path / "states.npy")
            actions = np.load(path / "actions.npy")
            wdl = np.load(path / "wdl.npy")
            hq = np.load(path / "hq.npy")
            print(
                f"[warmstart] Loaded cached dataset from {path} "
                f"({len(states):,} samples from {n_games:,} games)",
                flush=True,
            )
            return states, actions, wdl, hq, meta

    print(f"[warmstart] Generating {n_games:,} SearchBot games in parallel (seed={seed})...", flush=True)
    _generate_searchbot_games_jit(4, seed)
    t0 = time.perf_counter()
    s_buf, a_buf, w_buf, h_buf, lengths = _generate_searchbot_games_jit(n_games, seed)
    gen_sec = time.perf_counter() - t0

    total = int(lengths.sum())
    states = np.empty((total, defs.STATE_LEN), dtype=np.int8)
    actions = np.empty(total, dtype=np.int16)
    wdl = np.empty(total, dtype=np.int8)
    hq = np.empty((total, 2), dtype=np.float32)

    pos = 0
    for g in range(n_games):
        ln = int(lengths[g])
        if ln == 0:
            continue
        states[pos: pos + ln] = s_buf[g, :ln]
        actions[pos: pos + ln] = a_buf[g, :ln]
        wdl[pos: pos + ln] = w_buf[g, :ln]
        hq[pos: pos + ln] = h_buf[g, :ln]
        pos += ln

    meta = {
        "format": DATASET_FORMAT,
        "layout_version": defs.LAYOUT_VERSION,
        "n_games": int(n_games),
        "n_samples": int(total),
        "avg_actions_per_game": round(total / max(1, n_games), 2),
        "seed": int(seed),
        "generation_sec": round(gen_sec, 2),
        "win_rate_active": round(float(np.mean(wdl == 0)), 4),
        "draw_rate": round(float(np.mean(wdl == 1)), 4),
    }

    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "states.npy", states)
    np.save(path / "actions.npy", actions)
    np.save(path / "wdl.npy", wdl)
    np.save(path / "hq.npy", hq)
    with meta_file.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[warmstart] Generated {n_games:,} games -> {total:,} samples "
        f"({meta['avg_actions_per_game']:.1f} actions/game) in {gen_sec:.2f}s -> saved to {path}",
        flush=True,
    )
    return states, actions, wdl, hq, meta


def _build_smoothed_targets(
    action_idx: torch.Tensor,
    legal_mask: torch.Tensor,
    smoothing: float,
) -> torch.Tensor:
    bsz = legal_mask.shape[0]
    n_legal = legal_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    target = legal_mask.float() * (smoothing / n_legal)
    target.scatter_add_(
        1,
        action_idx.unsqueeze(1),
        torch.full((bsz, 1), 1.0 - smoothing, device=legal_mask.device),
    )
    return target


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Warm-start Compact HexHybridNet (Checkpoint 0) from SearchBot")
    p.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data" / "warmstart_searchbot"))
    p.add_argument("--shards-dir", type=str, default="", help="Distill from self-play shards dir (iter_XXXX.npz) instead of SearchBot")
    p.add_argument("--min-iter", type=int, default=0, help="Min shard iteration inclusive (with --shards-dir)")
    p.add_argument("--max-iter", type=int, default=-1, help="Max shard iteration inclusive (-1 = all)")
    p.add_argument("--strict-tiles-hash", action="store_true", help="Fail shard load if tiles_sha256 changed")
    p.add_argument("--run-dir", type=str, default=str(PROJECT_ROOT / "runs" / "warmstart_ckpt0_compact"))
    p.add_argument("--n-games", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-datagen", action="store_true")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.10)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--no-c6-aug", action="store_true")

    # Architecture preset (individual flags override the chosen preset when explicitly set)
    p.add_argument("--preset", type=str, default="medium", choices=tuple(MODEL_PRESETS))
    p.add_argument("--arch-version", type=int, default=None, choices=(1, 2, 3, 4), help="Override HexHybridNet arch_version (3=v3, 4=v4 tactical planes + cyclic policy)")
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--d-edge", type=int, default=None)
    p.add_argument("--nhead", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dim-ff", type=int, default=None)
    p.add_argument("--d-policy-pair", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--value-dropout", type=float, default=None)
    p.add_argument("--wdl-weight", type=float, default=0.70)
    p.add_argument("--battle-aux-weight", type=float, default=0.10, help="v3 E1 battle aux loss weight (shards mode)")
    p.add_argument("--st-val-weight", type=float, default=0.20, help="v3 E4 short-term value aux weight (shards mode)")
    p.add_argument("--opp-aux-weight", type=float, default=0.15, help="v3 E5 opp next-cell aux weight (shards mode)")

    p.add_argument("--arena-games", type=int, default=20)
    p.add_argument("--skip-arena", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_f = (run_dir / "train.log").open("w", encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None

        log("=" * 78)
        log(f"HexHybridNet Warm-Start (Checkpoint 0) | run_dir = {run_dir.resolve()}")
        if device.type == "cuda":
            log(f"Device: {torch.cuda.get_device_name(0)} | AMP: {amp_dtype} | C6_aug={not args.no_c6_aug}")
        log("=" * 78)

        use_shards_mode = bool(args.shards_dir)
        if use_shards_mode:
            sh_arrs, data_meta, sh_warns = load_shards_concat(
                args.shards_dir,
                min_iter=args.min_iter,
                max_iter=args.max_iter if args.max_iter >= 0 else None,
                strict_tiles_hash=args.strict_tiles_hash,
            )
            for sw in sh_warns:
                log(f"[shards][WARN] {sw}")
            states_np = sh_arrs["states"]
            policies_np = sh_arrs["policies"]
            wdl_np = sh_arrs["wdl"]
            hq_np = sh_arrs["hq_hp"]
            pol_mask_np = sh_arrs["policy_mask"]
            st_v_np = sh_arrs.get("short_term_v")
            opp_act_np = sh_arrs.get("opp_next_act")
            opp_val_np = sh_arrs.get("opp_next_valid")
            actions_np = None
            log(
                f"[shards] Loaded {data_meta['n_shards']} shards (iter {data_meta['iter_min']}..{data_meta['iter_max']}) -> "
                f"{data_meta['n_samples']:,} samples ({data_meta['n_policy_samples']:,} policy-labeled)"
            )
        else:
            states_np, actions_np, wdl_np, hq_np, data_meta = ensure_warmstart_dataset(
                args.data_dir, n_games=args.n_games, seed=args.seed, force=args.force_datagen
            )
            policies_np = None
            pol_mask_np = None
            st_v_np = opp_act_np = opp_val_np = None

        n_total = len(states_np)
        split_idx = int((1.0 - args.val_ratio) * n_total)

        tr_states = states_np[:split_idx]
        tr_wdl = wdl_np[:split_idx]
        tr_hq = hq_np[:split_idx]
        if use_shards_mode:
            tr_policies = policies_np[:split_idx]
            tr_pol_mask = pol_mask_np[:split_idx]
            tr_legal_masks = encode_full.legal_policy_masks_batch(tr_states)
            tr_occ, tr_surv, tr_bhq = compute_battle_aux_batch(tr_states)
            tr_st_v = st_v_np[:split_idx] if st_v_np is not None else np.zeros(split_idx, dtype=np.float32)
            tr_opp_act = opp_act_np[:split_idx] if opp_act_np is not None else np.full(split_idx, -1, dtype=np.int16)
            tr_opp_val = opp_val_np[:split_idx] if opp_val_np is not None else np.zeros(split_idx, dtype=np.uint8)
            tr_actions = None
        else:
            tr_actions = actions_np[:split_idx]
            tr_policies = tr_pol_mask = tr_legal_masks = None
            tr_occ = tr_surv = tr_bhq = tr_st_v = tr_opp_act = tr_opp_val = None

        model_config = get_model_preset(args.preset)
        overrides = {
            "arch_version": args.arch_version,
            "d_model": args.d_model,
            "d_edge": args.d_edge,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_ff,
            "d_policy_pair": args.d_policy_pair,
            "dropout": args.dropout,
            "value_dropout": args.value_dropout,
        }
        for k, v in overrides.items():
            if v is not None:
                model_config[k] = v
        model = HexHybridNet(**model_config).to(device)
        model_config["use_cyclic_policy"] = model.use_cyclic_policy
        use_v4 = model.arch_version >= 4
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[model] HexHybridNet preset={args.preset} | config={model_config} | params={n_params:,}")

        # Pre-encode validation set once onto GPU
        va_encoded = encode_full.encode_states(states_np[split_idx:], include_v4=use_v4)
        va_masks = encode_full.legal_policy_masks_batch(states_np[split_idx:])
        if use_shards_mode:
            va_pol_t = torch.from_numpy(np.ascontiguousarray(policies_np[split_idx:])).to(device)
            va_pm_t = torch.from_numpy(np.ascontiguousarray(pol_mask_np[split_idx:])).to(device)
            va_act_t = va_pol_t.argmax(dim=-1)
        else:
            va_pol_t = None
            va_pm_t = None
            va_act_t = torch.from_numpy(np.ascontiguousarray(actions_np[split_idx:].astype(np.int64))).to(device)

        va_bt_t = (
            torch.from_numpy(np.ascontiguousarray(va_encoded.board_tactical)).to(device)
            if use_v4 and va_encoded.board_tactical is not None
            else None
        )
        va_gt_t = (
            torch.from_numpy(np.ascontiguousarray(va_encoded.global_tactical)).to(device)
            if use_v4 and va_encoded.global_tactical is not None
            else None
        )

        val_tensors = (
            torch.from_numpy(np.ascontiguousarray(va_encoded.board_feats)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_encoded.my_hand_feats)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_encoded.my_hand_mask)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_encoded.opp_hand_feats)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_encoded.opp_hand_mask)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_encoded.deck_stats)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_encoded.global_feats)).to(device),
            torch.from_numpy(np.ascontiguousarray(va_masks)).to(device),
            va_act_t,
            torch.from_numpy(np.ascontiguousarray(wdl_np[split_idx:].astype(np.int64))).to(device),
            torch.from_numpy(np.ascontiguousarray(hq_np[split_idx:])).to(device),
        )
        log(f"[data] mode={'shards_distill' if use_shards_mode else 'searchbot'} | train={split_idx:,}, val={n_total - split_idx:,}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-5
        )

        metrics_path = run_dir / "metrics.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "val_loss", "val_pol_loss", "val_wdl_loss", "val_hq_loss", "val_top1_acc", "val_wdl_acc", "epoch_sec"]
            )

        rng = np.random.default_rng(args.seed + 7)
        best_val_loss = float("inf")
        ckpt_path = run_dir / "checkpoint_0.pt"

        # Reusable buffers for SearchBot on-the-fly C6 rotation each epoch
        if not use_shards_mode:
            rot_states = np.empty_like(tr_states)
            rot_actions = np.empty(split_idx, dtype=np.int64)
            rot_masks = np.empty((split_idx, encode_full.POLICY_SIZE), dtype=np.bool_)

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()

            if not use_shards_mode:
                if not args.no_c6_aug:
                    rot_steps = rng.integers(0, defs.N_ROTS, size=split_idx, dtype=np.int8)
                else:
                    rot_steps = np.zeros(split_idx, dtype=np.int8)
                _augment_supervised_c6_jit(tr_states, tr_actions, rot_steps, rot_states, rot_actions, rot_masks)
                tr_enc = encode_full.encode_states(rot_states, include_v4=use_v4)

            perm = rng.permutation(split_idx)
            model.train()
            n_batches = (split_idx + args.batch_size - 1) // args.batch_size
            tr_loss_t = torch.zeros((), device=device, dtype=torch.float32)

            use_v3_aux = use_shards_mode and model.arch_version >= 3
            for start in range(0, split_idx, args.batch_size):
                idx = perm[start: start + args.batch_size]
                t_occ = t_surv = t_bhq = t_stv = t_opp = t_oppv = None
                if use_shards_mode:
                    st_b = tr_states[idx]
                    pol_b = tr_policies[idx]
                    lm_b = tr_legal_masks[idx]
                    occ_b = tr_occ[idx]
                    surv_b = tr_surv[idx]
                    opp_b = tr_opp_act[idx]
                    if not args.no_c6_aug:
                        if use_v3_aux:
                            st_b, pol_b, lm_b, occ_b, surv_b, opp_b = augment_batch_c6_with_aux(
                                st_b, pol_b, lm_b, occ_b, surv_b, opp_b, rng
                            )
                        else:
                            st_b, pol_b, lm_b = encode_full.augment_batch_c6(st_b, pol_b, lm_b, rng)
                    enc_b = encode_full.encode_states(st_b, include_v4=use_v4)
                    target_pol = torch.from_numpy(pol_b).to(device, non_blocking=True)
                    lm = torch.from_numpy(lm_b).to(device, non_blocking=True)
                    pm_t = torch.from_numpy(tr_pol_mask[idx]).to(device, non_blocking=True)
                    wdl_t = torch.from_numpy(tr_wdl[idx].astype(np.int64)).to(device, non_blocking=True)
                    hq_t = torch.from_numpy(tr_hq[idx]).to(device, non_blocking=True)
                    if use_v3_aux:
                        t_occ = torch.from_numpy(occ_b).to(device, non_blocking=True)
                        t_surv = torch.from_numpy(surv_b).to(device, non_blocking=True)
                        t_bhq = torch.from_numpy(tr_bhq[idx]).to(device, non_blocking=True)
                        t_stv = torch.from_numpy(tr_st_v[idx]).to(device, non_blocking=True)
                        t_opp = torch.from_numpy(opp_b.astype(np.int64)).to(device, non_blocking=True)
                        t_oppv = torch.from_numpy(tr_opp_val[idx]).to(device, non_blocking=True)
                else:
                    bf = torch.from_numpy(tr_enc.board_feats[idx]).to(device, non_blocking=True)
                    mhf = torch.from_numpy(tr_enc.my_hand_feats[idx]).to(device, non_blocking=True)
                    mhm = torch.from_numpy(tr_enc.my_hand_mask[idx]).to(device, non_blocking=True)
                    ohf = torch.from_numpy(tr_enc.opp_hand_feats[idx]).to(device, non_blocking=True)
                    ohm = torch.from_numpy(tr_enc.opp_hand_mask[idx]).to(device, non_blocking=True)
                    ds = torch.from_numpy(tr_enc.deck_stats[idx]).to(device, non_blocking=True)
                    gf = torch.from_numpy(tr_enc.global_feats[idx]).to(device, non_blocking=True)
                    bt = (
                        torch.from_numpy(tr_enc.board_tactical[idx]).to(device, non_blocking=True)
                        if (use_v4 and tr_enc.board_tactical is not None)
                        else None
                    )
                    gt = (
                        torch.from_numpy(tr_enc.global_tactical[idx]).to(device, non_blocking=True)
                        if (use_v4 and tr_enc.global_tactical is not None)
                        else None
                    )
                    lm = torch.from_numpy(rot_masks[idx]).to(device, non_blocking=True)
                    act_i = torch.from_numpy(rot_actions[idx]).to(device, non_blocking=True)
                    wdl_t = torch.from_numpy(tr_wdl[idx].astype(np.int64)).to(device, non_blocking=True)
                    hq_t = torch.from_numpy(tr_hq[idx]).to(device, non_blocking=True)
                    target_pol = _build_smoothed_targets(act_i, lm, args.label_smoothing)
                    pm_t = None

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if use_shards_mode:
                        out = model.forward_train_encoded(enc_b, device) if use_v3_aux else model.forward_encoded(enc_b, device)
                    else:
                        out = model(bf, mhf, mhm, ohf, ohm, ds, gf, board_tactical=bt, global_tactical=gt)
                    loss, _ = compute_az_loss(
                        out,
                        target_pol,
                        wdl_t,
                        hq_t,
                        legal_mask=lm,
                        policy_mask=pm_t,
                        value_weight=args.wdl_weight,
                        battle_occ=t_occ,
                        battle_surv=t_surv,
                        battle_hq_dmg=t_bhq,
                        short_term_v=t_stv,
                        opp_next_act=t_opp,
                        opp_next_valid=t_oppv,
                        battle_aux_weight=args.battle_aux_weight,
                        st_val_weight=args.st_val_weight,
                        opp_aux_weight=args.opp_aux_weight,
                    )

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                tr_loss_t += loss.detach().float()

            scheduler.step()

            model.eval()
            n_va = val_tensors[0].shape[0]
            va_bs = 1024
            va_loss = va_pol = va_wdl = va_hq = 0.0
            top1_correct = top1_total = wdl_correct = 0
            va_batches = 0
            with torch.inference_mode():
                for start in range(0, n_va, va_bs):
                    end = min(start + va_bs, n_va)
                    bf, mhf, mhm, ohf, ohm, ds, gf, lm, act_i, wdl_t, hq_t = (
                        t[start:end] for t in val_tensors
                    )
                    if use_shards_mode:
                        target_pol = va_pol_t[start:end]
                        pm_va = va_pm_t[start:end]
                    else:
                        target_pol = _build_smoothed_targets(act_i, lm, args.label_smoothing)
                        pm_va = None
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        bt_va = va_bt_t[start:end] if va_bt_t is not None else None
                        gt_va = va_gt_t[start:end] if va_gt_t is not None else None
                        out = model(bf, mhf, mhm, ohf, ohm, ds, gf, board_tactical=bt_va, global_tactical=gt_va)
                        _, m = compute_az_loss(
                            out, target_pol, wdl_t, hq_t, legal_mask=lm, policy_mask=pm_va, value_weight=args.wdl_weight
                        )
                    va_loss += m["loss"]
                    va_pol += m["policy_loss"]
                    va_wdl += m["wdl_loss"]
                    va_hq += m["hq_loss"]
                    va_batches += 1

                    masked_logits = out.policy_logits.float().masked_fill(~lm, -1e9)
                    if use_shards_mode:
                        has_p = pm_va > 0.5
                        top1_correct += int(((masked_logits.argmax(dim=-1) == act_i) & has_p).sum().item())
                        top1_total += int(has_p.sum().item())
                    else:
                        top1_correct += int((masked_logits.argmax(dim=-1) == act_i).sum().item())
                        top1_total += int(end - start)
                    wdl_correct += int((out.wdl_logits.argmax(dim=-1) == wdl_t).sum().item())

            tr_loss = float(tr_loss_t.item()) / n_batches
            va_loss /= va_batches
            va_pol /= va_batches
            va_wdl /= va_batches
            va_hq /= va_batches
            top1_acc = 100.0 * top1_correct / max(1, top1_total)
            wdl_acc = 100.0 * wdl_correct / n_va
            wdl_acc = 100.0 * wdl_correct / n_va
            dt = time.perf_counter() - t0

            mark = ""
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                mark = " *best"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": model_config,
                        "engine_meta": engine_metadata(),
                        "iteration": 0,
                        "source": "warmstart_shards_distill_c6" if use_shards_mode else "warmstart_searchbot_c6",
                        "val_loss": va_loss,
                        "val_top1_acc": top1_acc,
                        "val_wdl_acc": wdl_acc,
                        "data_meta": data_meta,
                    },
                    ckpt_path,
                )

            log(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] "
                f"tr={tr_loss:.4f} | val={va_loss:.4f} (pol={va_pol:.4f}, wdl={va_wdl:.4f}, hq={va_hq:.4f}) | "
                f"top1={top1_acc:5.1f}% | wdl_acc={wdl_acc:5.1f}% | {dt:.1f}s{mark}"
            )
            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [epoch, f"{tr_loss:.5f}", f"{va_loss:.5f}", f"{va_pol:.5f}", f"{va_wdl:.5f}", f"{va_hq:.5f}", f"{top1_acc:.2f}", f"{wdl_acc:.2f}", f"{dt:.2f}"]
                )

        if not args.skip_arena:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            model.enable_cuda_graphs()
            log("-" * 78)
            log(f"[arena] Batched Arena Benchmark of Checkpoint 0 ({args.arena_games} paired games / matchup)...")
            bots_to_eval = [
                PolicyBot(model, device=device, name="Ckpt0-Policy"),
                EndgameSolverWrapper(
                    GumbelMCTSBot(model, device=device, num_simulations=24, max_considered_actions=12, name="Ckpt0-MCTS24"),
                    name="Ckpt0-MCTS24+S",
                ),
            ]
            opponents = [RandomBot(), HeuristicBot(), SearchBot(depth=2, beam_width=10), SearchBot(depth=3, beam_width=8)]
            for nb in bots_to_eval:
                for opp in opponents:
                    res = play_match_batched(nb, opp, n_games=args.arena_games, seed=8000)
                    log("  " + res.summary())
            log("=" * 78)
    finally:
        log_f.close()


if __name__ == "__main__":
    main()
