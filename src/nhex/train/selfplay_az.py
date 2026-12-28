"""
nhex.train.selfplay_az: Optimized Gumbel AlphaZero self-play & training loop
for Compact HexHybridNet (~600k params).

Optimizations included
----------------------
* CUDA Graphs on `best_model` for ultra-low-latency GPU inference.
* Adaptive phase-batched Gumbel MCTS (saturates GPU across parallel games AND
  tail games).
* KataGo-style Playout Cap Randomization: `full_search_prob` (25%) moves use
  full budget (`num_simulations=32`) and train Policy + Value; remaining 75%
  use fast budget (`fast_simulations=8`) and train Value (`WDL` + `HQ HP`) only.
* Exact C6 rotational augmentation (6x data for free) on-the-fly during training.
* Batched Arena (`play_match_batched`) for 15-20x faster evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .. import defs
from ..bots.arena import play_match_batched
from ..bots.heuristic_bot import HeuristicBot, SearchBot
from ..bots.neural_bot import (
    EndgameSolverWrapper,
    GumbelMCTSBot,
    load_hex_hybrid_checkpoint,
)
from ..encode import full as encode_full
from ..engine import rules, state as est
from ..mcts.gumbel import GumbelConfig, gumbel_search_batch
from ..models.compat import engine_metadata, inspect_checkpoint
from ..models.hex_hybrid_net import HexHybridNet, compute_az_loss

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ReplayBuffer:
    """Compact ring-buffer storing raw states, improved policy, outcomes, and playout cap mask."""

    def __init__(self, capacity: int = 300_000):
        self.capacity = int(capacity)
        self.states = np.empty((capacity, defs.STATE_LEN), dtype=np.int8)
        self.policies = np.empty((capacity, encode_full.POLICY_SIZE), dtype=np.float32)
        self.wdl = np.empty(capacity, dtype=np.int8)
        self.hq_hp = np.empty((capacity, 2), dtype=np.float32)
        self.legal_masks = np.empty((capacity, encode_full.POLICY_SIZE), dtype=np.bool_)
        self.policy_mask = np.empty(capacity, dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def add_game(
        self,
        game_states: list[np.ndarray],
        game_policies: list[np.ndarray],
        game_players: list[int],
        game_pol_mask: list[float],
        winner: int,
        hp1_norm: float,
        hp2_norm: float,
    ) -> int:
        n = len(game_states)
        if n == 0:
            return 0

        states_arr = np.stack(game_states, axis=0)
        masks_arr = encode_full.legal_policy_masks_batch(states_arr)

        for i in range(n):
            p = game_players[i]
            if winner == defs.WINNER_DRAW:
                w_cls = 1
            elif winner == p:
                w_cls = 0
            else:
                w_cls = 2

            idx = self.cursor
            self.states[idx] = states_arr[i]
            self.policies[idx] = game_policies[i]
            self.wdl[idx] = w_cls
            if p == defs.OWNER_P1:
                self.hq_hp[idx, 0] = hp1_norm
                self.hq_hp[idx, 1] = hp2_norm
            else:
                self.hq_hp[idx, 0] = hp2_norm
                self.hq_hp[idx, 1] = hp1_norm
            self.legal_masks[idx] = masks_arr[i]
            self.policy_mask[idx] = game_pol_mask[i]

            self.cursor = (self.cursor + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
        return n

    def sample_indices(
        self,
        batch_size: int,
        rng: np.random.Generator,
        recency_power: float = 0.75,
    ) -> np.ndarray:
        """
        Sample from the FIFO ring-buffer with gentle recency bias (`recency_power < 1`
        favors fresher self-play generations while retaining older buffer diversity;
        `1.0` = strictly uniform).
        """
        if self.size <= 1:
            return np.zeros(batch_size, dtype=np.int64)
        if recency_power == 1.0:
            return rng.integers(0, self.size, size=batch_size)
        # age=0 is newest (cursor-1), age=size-1 is oldest
        u = rng.random(batch_size)
        # Transform u in [0,1) so small ages occur more often when recency_power < 1
        ages = (np.power(u, 1.0 / recency_power) * self.size).astype(np.int64)
        ages = np.clip(ages, 0, self.size - 1)
        newest = (self.cursor - 1) % self.capacity
        return (newest - ages) % self.capacity

    def save_to_dir(self, buf_dir: Path) -> None:
        buf_dir.mkdir(parents=True, exist_ok=True)
        n = self.size
        np.save(buf_dir / "states.npy", self.states[:n])
        np.save(buf_dir / "policies.npy", self.policies[:n])
        np.save(buf_dir / "wdl.npy", self.wdl[:n])
        np.save(buf_dir / "hq_hp.npy", self.hq_hp[:n])
        np.save(buf_dir / "legal_masks.npy", self.legal_masks[:n])
        np.save(buf_dir / "policy_mask.npy", self.policy_mask[:n])
        meta = {
            "size": int(self.size),
            "cursor": int(self.cursor),
            "capacity": int(self.capacity),
            "state_len": int(defs.STATE_LEN),
            "policy_size": int(encode_full.POLICY_SIZE),
        }
        (buf_dir / "buffer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_from_dir(self, buf_dir: Path) -> None:
        meta = json.loads((buf_dir / "buffer_meta.json").read_text(encoding="utf-8"))
        if int(meta["state_len"]) != defs.STATE_LEN or int(meta["policy_size"]) != encode_full.POLICY_SIZE:
            raise ValueError(
                f"Incompatible replay buffer dimensions: state_len={meta['state_len']} (cur {defs.STATE_LEN}), "
                f"policy_size={meta['policy_size']} (cur {encode_full.POLICY_SIZE})"
            )
        n = min(int(meta["size"]), self.capacity)
        self.states[:n] = np.load(buf_dir / "states.npy")[:n]
        self.policies[:n] = np.load(buf_dir / "policies.npy")[:n]
        self.wdl[:n] = np.load(buf_dir / "wdl.npy")[:n]
        self.hq_hp[:n] = np.load(buf_dir / "hq_hp.npy")[:n]
        self.legal_masks[:n] = np.load(buf_dir / "legal_masks.npy")[:n]
        self.policy_mask[:n] = np.load(buf_dir / "policy_mask.npy")[:n]
        self.size = n
        self.cursor = int(meta["cursor"]) % self.capacity


def generate_selfplay_games(
    model: HexHybridNet,
    device: torch.device,
    buffer: ReplayBuffer,
    n_games: int,
    parallel_games: int,
    full_cfg: GumbelConfig,
    fast_cfg: GumbelConfig | None = None,
    full_search_prob: float = 0.25,
    seed: int = 42,
) -> dict[str, float]:
    """
    Run `n_games` parallel GPU-batched Gumbel AlphaZero self-play games with
    optional KataGo Playout Cap Randomization (`fast_cfg` + `full_search_prob`).
    """
    rng = np.random.default_rng(seed)
    n_slots = min(n_games, parallel_games)
    use_cap_rand = fast_cfg is not None and 0.0 < full_search_prob < 1.0

    alive = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    slot_states = np.zeros((n_slots, defs.STATE_LEN), dtype=np.int8)
    slot_active = [True] * n_slots
    slot_hist_s: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    slot_hist_p: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    slot_hist_pl: list[list[int]] = [[] for _ in range(n_slots)]
    slot_hist_pm: list[list[float]] = [[] for _ in range(n_slots)]

    games_started = 0
    for s in range(n_slots):
        est.new_game(slot_states[s], int(rng.integers(1, 2**31 - 1)))
        games_started += 1

    games_done = 0
    samples_added = 0
    full_moves = 0
    fast_moves = 0
    p1_wins = p2_wins = draws = 0
    heg_vs_bor_games = 0
    heg_vs_bor_wins = 0.0
    total_turns = 0
    t0 = time.perf_counter()

    while games_done < n_games:
        active_idx = [s for s in range(n_slots) if slot_active[s]]
        if not active_idx:
            break

        if use_cap_rand:
            is_full = rng.random(len(active_idx)) < full_search_prob
            full_slots = [slot for slot, flag in zip(active_idx, is_full) if flag]
            fast_slots = [slot for slot, flag in zip(active_idx, is_full) if not flag]
        else:
            full_slots = active_idx
            fast_slots = []

        step_results: list[tuple[int, np.ndarray, np.ndarray, float]] = []

        if full_slots:
            acts_f, pi_f, _ = gumbel_search_batch(
                slot_states[full_slots], model, device, rng, cfg=full_cfg
            )
            full_moves += len(full_slots)
            for li, slot in enumerate(full_slots):
                step_results.append((slot, acts_f[li], pi_f[li], 1.0))

        if fast_slots:
            acts_q, pi_q, _ = gumbel_search_batch(
                slot_states[fast_slots], model, device, rng, cfg=fast_cfg
            )
            fast_moves += len(fast_slots)
            for li, slot in enumerate(fast_slots):
                step_results.append((slot, acts_q[li], pi_q[li], 0.0))

        for slot, act, pi, p_mask in step_results:
            st = slot_states[slot]
            cur_player = int(st[defs.META_PLAYER])
            slot_hist_s[slot].append(st.copy())
            slot_hist_p[slot].append(pi.copy())
            slot_hist_pl[slot].append(cur_player)
            slot_hist_pm[slot].append(p_mask)

            rules.step_action(st, act, alive, prebattle, dummy_log, 0)

            if st[defs.META_DONE] != 0 or len(slot_hist_s[slot]) >= 420:
                if st[defs.META_DONE] != 0:
                    w = int(st[defs.META_WINNER])
                    hp1 = float(rules.hq_hp(st, defs.OWNER_P1)) / 20.0
                    hp2 = float(rules.hq_hp(st, defs.OWNER_P2)) / 20.0
                    samples_added += buffer.add_game(
                        slot_hist_s[slot],
                        slot_hist_p[slot],
                        slot_hist_pl[slot],
                        slot_hist_pm[slot],
                        w,
                        hp1,
                        hp2,
                    )
                    if w == defs.OWNER_P1:
                        p1_wins += 1
                    elif w == defs.OWNER_P2:
                        p2_wins += 1
                    else:
                        draws += 1
                    a1 = int(st[defs.META_ARMY_P1])
                    a2 = int(st[defs.META_ARMY_P2])
                    if a1 != a2:
                        heg_vs_bor_games += 1
                        heg_owner = defs.OWNER_P1 if a1 == defs.ARMY_HEGEMONY else defs.OWNER_P2
                        if w == heg_owner:
                            heg_vs_bor_wins += 1.0
                        elif w == defs.WINNER_DRAW:
                            heg_vs_bor_wins += 0.5
                    total_turns += int(st[defs.META_TURN])
                    games_done += 1

                slot_hist_s[slot].clear()
                slot_hist_p[slot].clear()
                slot_hist_pl[slot].clear()
                slot_hist_pm[slot].clear()

                if games_started < n_games:
                    est.new_game(slot_states[slot], int(rng.integers(1, 2**31 - 1)))
                    games_started += 1
                else:
                    slot_active[slot] = False

    dt = time.perf_counter() - t0
    return {
        "games": float(games_done),
        "samples": float(samples_added),
        "full_moves": float(full_moves),
        "fast_moves": float(fast_moves),
        "sec": dt,
        "games_per_min": games_done / max(dt / 60.0, 1e-6),
        "avg_turns": total_turns / max(1, games_done),
        "p1_win_rate": p1_wins / max(1, games_done),
        "draw_rate": draws / max(1, games_done),
        "heg_vs_bor_rate": heg_vs_bor_wins / max(1, heg_vs_bor_games),
    }


def _update_ema_inplace(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    """In-place EMA update (preserves GPU tensor addresses -> 100% CUDA-Graph safe!)."""
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
            p_ema.mul_(decay).add_(p_src, alpha=1.0 - decay)
        for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
            b_ema.copy_(b_src)


def train_on_buffer(
    model: HexHybridNet,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    device: torch.device,
    steps: int,
    batch_size: int,
    rng: np.random.Generator,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    use_c6_aug: bool = True,
    recency_power: float = 0.75,
) -> dict[str, float]:
    model.train()
    acc = {"loss": 0.0, "policy_loss": 0.0, "wdl_loss": 0.0, "hq_loss": 0.0}

    for _ in range(steps):
        idx = buffer.sample_indices(batch_size, rng, recency_power=recency_power)
        states_b = buffer.states[idx]
        pol_b = buffer.policies[idx]
        mask_b = buffer.legal_masks[idx]
        if use_c6_aug:
            states_b, pol_b, mask_b = encode_full.augment_batch_c6(states_b, pol_b, mask_b, rng)

        encoded = encode_full.encode_states(states_b)
        target_pol = torch.from_numpy(pol_b).to(device, non_blocking=True)
        target_wdl = torch.from_numpy(buffer.wdl[idx].astype(np.int64)).to(device, non_blocking=True)
        target_hq = torch.from_numpy(buffer.hq_hp[idx]).to(device, non_blocking=True)
        legal_mask = torch.from_numpy(mask_b).to(device, non_blocking=True)
        pol_mask = torch.from_numpy(buffer.policy_mask[idx]).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_encoded(encoded, device)
            loss, m = compute_az_loss(
                out,
                target_pol,
                target_wdl,
                target_hq,
                legal_mask=legal_mask,
                policy_mask=pol_mask,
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

        for k in acc:
            acc[k] += m[k]

    for k in acc:
        acc[k] /= max(1, steps)
    return acc


def _resolve_resume_paths(resume_arg: str) -> tuple[Path, Path, Path]:
    """
    Accept a run directory, a `train_state.json` manifest, or a `.pt` training
    checkpoint path and return `(run_dir, state_pt_path, buffer_dir)`.
    """
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Resume target does not exist: {p}")
    if p.is_dir():
        run_dir = p
        manifest = run_dir / "train_state.json"
        if manifest.exists():
            info = json.loads(manifest.read_text(encoding="utf-8"))
            pt_path = run_dir / info.get("checkpoint_file", "train_state_latest.pt")
            buf_dir = run_dir / info.get("buffer_dir", "buffer_ckpt")
            return run_dir, pt_path, buf_dir
        return run_dir, run_dir / "train_state_latest.pt", run_dir / "buffer_ckpt"
    if p.suffix.lower() == ".json":
        run_dir = p.parent
        info = json.loads(p.read_text(encoding="utf-8"))
        pt_path = run_dir / info.get("checkpoint_file", "train_state_latest.pt")
        buf_dir = run_dir / info.get("buffer_dir", "buffer_ckpt")
        return run_dir, pt_path, buf_dir
    # Direct `.pt` training state file
    return p.parent, p, p.parent / "buffer_ckpt"


def _verify_resume_compatibility(ckpt: dict, strict_tiles_hash: bool = False) -> list[str]:
    """Check engine_meta & state_dict compatibility of a training-resume checkpoint."""
    cur = engine_metadata()
    meta = ckpt.get("engine_meta", {})
    errors: list[str] = []
    warnings: list[str] = []

    if not meta:
        errors.append("Brak 'engine_meta' w pliku wznowienia treningu.")
    else:
        for key, label in (
            ("layout_version", "LAYOUT_VERSION"),
            ("state_len", "STATE_LEN"),
            ("tile_feat_dim", "TILE_FEAT_DIM"),
            ("global_feat_dim", "GLOBAL_FEAT_DIM"),
            ("policy_size", "POLICY_SIZE"),
            ("n_deck_types", "N_DECK_TYPES"),
        ):
            if int(meta.get(key, -1)) != int(cur[key]):
                errors.append(f"{label}: checkpoint={meta.get(key)} != obecny={cur[key]}")
        saved_hash = meta.get("tiles_sha256")
        if saved_hash != cur["tiles_sha256"]:
            msg = f"tiles_sha256 różni się (checkpoint={saved_hash} != obecny={cur['tiles_sha256']})"
            if strict_tiles_hash:
                errors.append(msg)
            else:
                warnings.append(msg)

    if "model_state_dict" not in ckpt or "optimizer_state_dict" not in ckpt:
        errors.append("Plik nie jest pełnym checkpointem treningowym (brak model/optimizer_state_dict).")

    if errors:
        raise ValueError("Niezgodny checkpoint treningowy do wznowienia: " + "; ".join(errors))
    return warnings


def _save_training_checkpoint(
    run_dir: Path,
    iteration: int,
    total_iterations: int,
    model: HexHybridNet,
    actor_model: HexHybridNet,
    best_model: HexHybridNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    buffer: ReplayBuffer,
    train_rng: np.random.Generator,
    model_config: dict,
    best_s3_score: float,
    keep_snapshot: bool = False,
) -> Path:
    meta = engine_metadata()
    payload = {
        "format": "nhex_selfplay_resume_v1",
        "iteration": int(iteration),
        "total_iterations": int(total_iterations),
        "model_state_dict": model.state_dict(),
        "actor_state_dict": actor_model.state_dict(),
        "best_state_dict": best_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "train_rng_state": train_rng.bit_generator.state,
        "model_config": model_config,
        "engine_meta": meta,
        "best_s3_score": float(best_s3_score),
    }

    latest_pt = run_dir / "train_state_latest.pt"
    tmp_pt = run_dir / "train_state_latest.pt.tmp"
    torch.save(payload, tmp_pt)
    tmp_pt.replace(latest_pt)

    if keep_snapshot:
        snap_pt = run_dir / f"train_state_it{iteration:03d}.pt"
        torch.save(payload, snap_pt)

    buf_dir = run_dir / "buffer_ckpt"
    buffer.save_to_dir(buf_dir)

    manifest = {
        "format": "nhex_selfplay_resume_v1",
        "iteration": int(iteration),
        "total_iterations": int(total_iterations),
        "checkpoint_file": latest_pt.name,
        "buffer_dir": buf_dir.name,
        "buffer_size": int(buffer.size),
        "best_s3_score": float(best_s3_score),
        "model_config": model_config,
        "engine_meta": meta,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path = run_dir / "train_state.json"
    tmp_json = run_dir / "train_state.json.tmp"
    tmp_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_json.replace(manifest_path)
    return manifest_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optimized Gumbel AlphaZero self-play for HexHybridNet")
    p.add_argument("--init-checkpoint", type=str, default="")
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="Resume training from a run directory, train_state.json, or train_state_*.pt file",
    )
    p.add_argument("--strict-tiles-hash", action="store_true", help="Fail resume if tiles_sha256 changed")
    p.add_argument("--save-state-every", type=int, default=5, help="Save full resumable training state every N iters")
    p.add_argument("--run-dir", type=str, default="")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--iterations", type=int, default=25)
    p.add_argument("--games-per-iter", type=int, default=192)
    p.add_argument("--warmup-games", type=int, default=384, help="On-policy buffer warmup games before Iter 1")
    p.add_argument("--parallel-games", type=int, default=64)
    p.add_argument("--num-simulations", type=int, default=32)
    p.add_argument("--max-considered", type=int, default=16)
    p.add_argument("--fast-simulations", type=int, default=8)
    p.add_argument("--fast-considered", type=int, default=6)
    p.add_argument("--full-search-prob", type=float, default=0.25)

    p.add_argument("--buffer-capacity", type=int, default=250_000)
    p.add_argument("--recency-power", type=float, default=0.75, help="Recency sampling bias (<1 favors fresher data)")
    p.add_argument("--replay-ratio", type=float, default=2.0, help="Target gradient samples per new self-play sample")
    p.add_argument("--train-steps", type=int, default=0, help="If >0 overrides dynamic replay-ratio step count")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=8e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.70, help="Actor EMA decay per iteration (0=always latest)")
    p.add_argument("--no-c6-aug", action="store_true")
    p.add_argument("--no-cuda-graphs", action="store_true")

    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-games", type=int, default=30)
    p.add_argument("--eval-sims", type=int, default=24)
    p.add_argument("--promote-threshold", type=float, default=0.51)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resume_ckpt = None
    resume_buf_dir: Path | None = None
    resume_warnings: list[str] = []
    start_iter = 1

    if args.resume:
        res_run_dir, res_pt, resume_buf_dir = _resolve_resume_paths(args.resume)
        resume_ckpt = torch.load(res_pt, map_location="cpu", weights_only=False)
        resume_warnings = _verify_resume_compatibility(resume_ckpt, strict_tiles_hash=args.strict_tiles_hash)
        run_dir = Path(args.run_dir) if args.run_dir else res_run_dir
        start_iter = int(resume_ckpt["iteration"]) + 1
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(args.run_dir) if args.run_dir else PROJECT_ROOT / "runs" / f"gumbel_az_{ts}"

    run_dir.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if (resume_ckpt is not None and (run_dir / "train.log").exists()) else "w"
    log_f = (run_dir / "train.log").open(log_mode, encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None

        if resume_ckpt is not None:
            model_config = resume_ckpt["model_config"]
            model = HexHybridNet(**model_config).to(device)
            model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
            log(f"[resume] Loaded compatible training state from iter {resume_ckpt['iteration']} ({args.resume})")
            for w in resume_warnings:
                log(f"[resume][WARN] {w}")
        elif args.init_checkpoint:
            model, init_ckpt = load_hex_hybrid_checkpoint(args.init_checkpoint, device=device, verify=True)
            model_config = init_ckpt.get("model_config", {})
            log(f"[init] Verified & loaded warm-start checkpoint: {args.init_checkpoint}")
        else:
            model_config = {
                "d_model": 96,
                "d_edge": 36,
                "nhead": 6,
                "num_layers": 4,
                "dim_feedforward": 192,
                "d_policy_pair": 48,
                "dropout": 0.05,
                "value_dropout": 0.20,
            }
            model = HexHybridNet(**model_config).to(device)
            log("[init] Starting fresh Compact HexHybridNet from random weights")

        # Continuous EMA actor generates self-play games (avoids 30-game gating stalls!)
        actor_model = HexHybridNet(**model_config).to(device)
        best_model = HexHybridNet(**model_config).to(device)
        if resume_ckpt is not None:
            actor_model.load_state_dict(resume_ckpt["actor_state_dict"], strict=True)
            best_model.load_state_dict(resume_ckpt["best_state_dict"], strict=True)
        else:
            actor_model.load_state_dict(model.state_dict())
            best_model.load_state_dict(model.state_dict())
        actor_model.eval()
        best_model.eval()

        if not args.no_cuda_graphs and device.type == "cuda":
            actor_model.enable_cuda_graphs()
            best_model.enable_cuda_graphs()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.iterations), eta_min=args.min_lr
        )
        buffer = ReplayBuffer(capacity=args.buffer_capacity)
        train_rng = np.random.default_rng(args.seed + 500)

        if resume_ckpt is not None:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if args.iterations > scheduler.T_max:
                scheduler.T_max = int(args.iterations)
            if scaler is not None and resume_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            if "train_rng_state" in resume_ckpt:
                train_rng.bit_generator.state = resume_ckpt["train_rng_state"]
            if resume_buf_dir is not None and (resume_buf_dir / "buffer_meta.json").exists():
                buffer.load_from_dir(resume_buf_dir)
                log(f"[resume] Restored ReplayBuffer: {buffer.size:,} samples (cursor={buffer.cursor:,})")

        full_cfg = GumbelConfig(
            num_simulations=args.num_simulations,
            max_considered_actions=args.max_considered,
            add_gumbel_noise=True,
            gumbel_scale=1.0,
            gumbel_late_scale=0.65,
            gumbel_late_turn=12,
            randomize_undrawn=True,
            target_eval_batch=64,
        )
        fast_cfg = (
            GumbelConfig(
                num_simulations=args.fast_simulations,
                max_considered_actions=args.fast_considered,
                add_gumbel_noise=True,
                gumbel_scale=0.50,
                gumbel_late_scale=0.35,
                gumbel_late_turn=12,
                randomize_undrawn=True,
                target_eval_batch=64,
            )
            if args.full_search_prob < 1.0
            else None
        )

        best_ckpt_path = run_dir / "best.pt"
        metrics_path = run_dir / "metrics.csv"

        if resume_ckpt is None:
            torch.save(
                {
                    "model_state_dict": best_model.state_dict(),
                    "model_config": model_config,
                    "engine_meta": engine_metadata(),
                    "iteration": 0,
                },
                best_ckpt_path,
            )
            with metrics_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        "iter", "sp_games", "sp_sec", "g_per_min", "buf_size", "steps", "lr",
                        "loss", "pol_loss", "wdl_loss", "hq_loss", "draw_rate", "heg_vs_bor",
                        "vs_heur", "vs_search2", "vs_search3", "vs_best",
                    ]
                )

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log("=" * 84)
        log(f"Gumbel AlphaZero Self-Play (EMA + FIFO Recency) | run_dir = {run_dir.resolve()}")
        log(
            f"Model: {n_params:,} params | cuda_graphs={not args.no_cuda_graphs and device.type == 'cuda'} | "
            f"C6_aug={not args.no_c6_aug} | ema_decay={args.ema_decay} | recency={args.recency_power}"
        )
        log(
            f"SelfPlay: iters={start_iter}..{args.iterations}, warmup={args.warmup_games}g, games/iter={args.games_per_iter}, "
            f"parallel={args.parallel_games}, full={args.num_simulations}s ({args.full_search_prob*100:.0f}%), "
            f"fast={args.fast_simulations}s, buf_cap={args.buffer_capacity:,}, save_state_every={args.save_state_every}"
        )
        log("=" * 84)

        if resume_ckpt is None:
            # Iter 0 baseline Arena measurement on fixed seeds
            base_bot = EndgameSolverWrapper(
                GumbelMCTSBot(
                    best_model,
                    device=device,
                    num_simulations=args.eval_sims,
                    max_considered_actions=min(12, args.max_considered),
                    name="AZ-it0",
                ),
                name="AZ-it0+S",
            )
            b_h = play_match_batched(base_bot, HeuristicBot(), n_games=args.eval_games, seed=9000)
            b_s2 = play_match_batched(base_bot, SearchBot(depth=2, beam_width=10), n_games=args.eval_games, seed=9500)
            b_s3 = play_match_batched(base_bot, SearchBot(depth=3, beam_width=8), n_games=args.eval_games, seed=9700)
            log(
                f"[Iter 00/{args.iterations:02d}] Baseline Arena ({args.eval_games}g) -> "
                f"vsH={b_h.score_a*100:5.1f}% | vsS2={b_s2.score_a*100:5.1f}% | vsS3={b_s3.score_a*100:5.1f}%"
            )

            # Pre-populate ReplayBuffer with pure on-policy self-play games before Iter 1
            if args.warmup_games > 0:
                w_stats = generate_selfplay_games(
                    model=actor_model,
                    device=device,
                    buffer=buffer,
                    n_games=args.warmup_games,
                    parallel_games=args.parallel_games,
                    full_cfg=full_cfg,
                    fast_cfg=fast_cfg,
                    full_search_prob=args.full_search_prob,
                    seed=args.seed + 999,
                )
                log(
                    f"[Warmup] Pre-populated buffer with {int(w_stats['games'])} on-policy games -> "
                    f"{buffer.size:,} samples in {w_stats['sec']:.1f}s ({w_stats['games_per_min']:.0f} g/min) | "
                    f"draws={w_stats['draw_rate']*100:.1f}% HegVsBor={w_stats['heg_vs_bor_rate']*100:.1f}%"
                )

            best_s3_score = b_s3.score_a
        else:
            best_s3_score = float(resume_ckpt.get("best_s3_score", 0.0))

        for it in range(start_iter, args.iterations + 1):
            sp_stats = generate_selfplay_games(
                model=actor_model,
                device=device,
                buffer=buffer,
                n_games=args.games_per_iter,
                parallel_games=args.parallel_games,
                full_cfg=full_cfg,
                fast_cfg=fast_cfg,
                full_search_prob=args.full_search_prob,
                seed=args.seed + it * 10_000,
            )

            # Dynamic step count proportional to new samples (prevents cold-buffer overfitting)
            if args.train_steps > 0:
                eff_steps = args.train_steps
            else:
                new_samples = max(1, int(sp_stats["samples"]))
                eff_steps = int(round((new_samples * args.replay_ratio) / args.batch_size))
                eff_steps = max(40, min(200, eff_steps))

            cur_lr = optimizer.param_groups[0]["lr"]
            t_tr = time.perf_counter()
            tr_stats = train_on_buffer(
                model=model,
                optimizer=optimizer,
                buffer=buffer,
                device=device,
                steps=eff_steps,
                batch_size=args.batch_size,
                rng=train_rng,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                scaler=scaler,
                use_c6_aug=not args.no_c6_aug,
                recency_power=args.recency_power,
            )
            scheduler.step()
            tr_sec = time.perf_counter() - t_tr

            # Continuous EMA update into CUDA-Graph-backed actor_model (zero stall!)
            _update_ema_inplace(actor_model, model, decay=args.ema_decay)
            actor_model.eval()

            torch.save(
                {
                    "model_state_dict": actor_model.state_dict(),
                    "raw_model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "engine_meta": engine_metadata(),
                    "iteration": it,
                },
                run_dir / "latest.pt",
            )

            vs_heur = vs_s2 = vs_s3 = vs_best = float("nan")
            promoted = False
            if it % args.eval_every == 0 or it == args.iterations:
                cand_bot = EndgameSolverWrapper(
                    GumbelMCTSBot(
                        actor_model,
                        device=device,
                        num_simulations=args.eval_sims,
                        max_considered_actions=min(12, args.max_considered),
                        name=f"AZ-ema{it}",
                    ),
                    name=f"AZ-ema{it}+S",
                )
                best_bot = EndgameSolverWrapper(
                    GumbelMCTSBot(
                        best_model,
                        device=device,
                        num_simulations=args.eval_sims,
                        max_considered_actions=min(12, args.max_considered),
                        name="AZ-best",
                    ),
                    name="AZ-best+S",
                )
                r_h = play_match_batched(cand_bot, HeuristicBot(), n_games=args.eval_games, seed=9000)
                r_s2 = play_match_batched(cand_bot, SearchBot(depth=2, beam_width=10), n_games=args.eval_games, seed=9500)
                r_s3 = play_match_batched(cand_bot, SearchBot(depth=3, beam_width=8), n_games=args.eval_games, seed=9700)
                r_b = play_match_batched(cand_bot, best_bot, n_games=args.eval_games, seed=9900 + it * 31)
                vs_heur = r_h.score_a * 100.0
                vs_s2 = r_s2.score_a * 100.0
                vs_s3 = r_s3.score_a * 100.0
                vs_best = r_b.score_a * 100.0

                if r_s3.score_a > best_s3_score:
                    best_s3_score = r_s3.score_a
                    torch.save(
                        {
                            "model_state_dict": actor_model.state_dict(),
                            "model_config": model_config,
                            "engine_meta": engine_metadata(),
                            "iteration": it,
                            "vs_s3": vs_s3,
                        },
                        run_dir / "best_vs_s3.pt",
                    )

                if r_b.score_a >= args.promote_threshold:
                    best_model.load_state_dict(actor_model.state_dict())
                    best_model.eval()
                    torch.save(
                        {
                            "model_state_dict": best_model.state_dict(),
                            "model_config": model_config,
                            "engine_meta": engine_metadata(),
                            "iteration": it,
                            "vs_h": vs_heur,
                            "vs_s2": vs_s2,
                            "vs_s3": vs_s3,
                        },
                        best_ckpt_path,
                    )
                    promoted = True

            promo_tag = " *PROMOTED*" if promoted else ""
            eval_str = (
                f" | vsH={vs_heur:4.1f}% vsS2={vs_s2:4.1f}% vsS3={vs_s3:4.1f}% vsBest={vs_best:4.1f}%{promo_tag}"
                if not np.isnan(vs_heur)
                else ""
            )
            log(
                f"[Iter {it:02d}/{args.iterations:02d}] "
                f"sp={int(sp_stats['games'])}g/{sp_stats['sec']:.1f}s ({sp_stats['games_per_min']:.0f} g/min, "
                f"buf={buffer.size:,}, dr={sp_stats['draw_rate']*100:.1f}%, H/B={sp_stats['heg_vs_bor_rate']*100:.0f}%) | "
                f"tr={eff_steps}st/{tr_sec:.1f}s lr={cur_lr:.1e} loss={tr_stats['loss']:.4f} "
                f"(pol={tr_stats['policy_loss']:.4f}, wdl={tr_stats['wdl_loss']:.4f}, hq={tr_stats['hq_loss']:.4f})"
                f"{eval_str}"
            )
            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        it,
                        int(sp_stats["games"]),
                        f"{sp_stats['sec']:.1f}",
                        f"{sp_stats['games_per_min']:.1f}",
                        buffer.size,
                        eff_steps,
                        f"{cur_lr:.6f}",
                        f"{tr_stats['loss']:.5f}",
                        f"{tr_stats['policy_loss']:.5f}",
                        f"{tr_stats['wdl_loss']:.5f}",
                        f"{tr_stats['hq_loss']:.5f}",
                        f"{sp_stats['draw_rate']*100:.2f}",
                        f"{sp_stats['heg_vs_bor_rate']*100:.2f}",
                        "" if np.isnan(vs_heur) else f"{vs_heur:.2f}",
                        "" if np.isnan(vs_s2) else f"{vs_s2:.2f}",
                        "" if np.isnan(vs_s3) else f"{vs_s3:.2f}",
                        "" if np.isnan(vs_best) else f"{vs_best:.2f}",
                    ]
                )

            if (args.save_state_every > 0 and it % args.save_state_every == 0) or it == args.iterations:
                manifest_p = _save_training_checkpoint(
                    run_dir=run_dir,
                    iteration=it,
                    total_iterations=args.iterations,
                    model=model,
                    actor_model=actor_model,
                    best_model=best_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    buffer=buffer,
                    train_rng=train_rng,
                    model_config=model_config,
                    best_s3_score=best_s3_score,
                    keep_snapshot=(it % max(10, args.save_state_every * 2) == 0 or it == args.iterations),
                )
                log(f"  [ckpt] Saved resumable training state -> {manifest_p.name} (iter={it}, buf={buffer.size:,})")
    finally:
        log_f.close()


if __name__ == "__main__":
    main()
