"""
nhex.train.battle_mock: clean training & evaluation script for Neuromer on the
1M random 19/19 battle mock benchmark.

Features:
* Reuses cached dataset on disk (or generates it automatically via Numba).
* Symmetric quantile target scaling fitted ONLY on train split (preserves y=0,
  maps ~98% of targets into [-1, 1] without hard clipping rare outliers).
* Pure linear scalar head + MSE loss + AdamW + CosineAnnealingLR + BF16 AMP on CUDA.
* Logs real-time progress to both stdout and `<run_dir>/train.log` + `metrics.csv`.
* Evaluates validation MSE, unscaled MAE (in surviving units), and Pairwise Accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .. import defs
from ..datagen.battle_mock import ensure_dataset, generate_battle_samples
from ..encode import v2 as encode_v2
from ..models.hex_gnn import HexGNN
from ..models.hex_hybrid import HexHybrid
from ..models.neuromer import Neuromer
from ..models.rel_neuromer import RelNeuromer

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class TeeLogger:
    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = log_path.open("w", encoding="utf-8", buffering=1)

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        self._file.write(msg + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def pairwise_accuracy(
    preds: np.ndarray,
    targets: np.ndarray,
    num_pairs: int = 50_000,
    seed: int = 12345,
) -> float:
    rng = np.random.default_rng(seed)
    n = len(targets)
    # Vectorized oversampling of random pairs; filter to y1 != y2
    draw = int(num_pairs * 1.4) + 1024
    idx1 = rng.integers(0, n, size=draw)
    idx2 = rng.integers(0, n, size=draw)
    y1 = targets[idx1]
    y2 = targets[idx2]
    diff = y1 != y2
    idx1 = idx1[diff][:num_pairs]
    idx2 = idx2[diff][:num_pairs]
    if len(idx1) == 0:
        return 0.0
    correct = (targets[idx1] > targets[idx2]) == (preds[idx1] > preds[idx2])
    return float(np.mean(correct) * 100.0)


@torch.no_grad()
def predict_batched(
    model: nn.Module,
    X: torch.Tensor,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    n = X.shape[0]
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X[start:end]
        if xb.device != device:
            xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(xb).squeeze(-1)
        preds[start:end] = out.float().cpu().numpy()
    return preds


def train_one_epoch(
    model: nn.Module,
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    gen: torch.Generator,
    show_progress: bool = True,
) -> float:
    model.train()
    n = X_train.shape[0]
    perm = torch.randperm(n, generator=gen, device=X_train.device)

    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    n_batches = (n + batch_size - 1) // batch_size
    report_every = max(1, n_batches // 5)

    for b_idx, start in enumerate(range(0, n, batch_size), start=1):
        idx = perm[start: start + batch_size]
        xb = X_train[idx]
        yb = Y_train[idx]
        if xb.device != device:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(xb).squeeze(-1)
            loss = criterion(pred, yb)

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

        total_loss_t += loss.detach().float()

        if show_progress and (b_idx % report_every == 0 or b_idx == n_batches):
            pct = 100.0 * b_idx / n_batches
            running = float(total_loss_t.item()) / b_idx
            sys.stdout.write(
                f"\r  batch {b_idx:4d}/{n_batches} ({pct:5.1f}%) | running_mse={running:.5f}"
            )
            sys.stdout.flush()

    if show_progress:
        sys.stdout.write("\r" + " " * 72 + "\r")
        sys.stdout.flush()

    return float(total_loss_t.item()) / n_batches


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    X_val: torch.Tensor,
    Y_val_scaled: torch.Tensor,
    Y_val_raw: np.ndarray,
    y_scale: float,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    num_pairs: int = 30_000,
) -> tuple[float, float, float]:
    preds_scaled = predict_batched(model, X_val, batch_size, device, use_amp, amp_dtype)
    val_targets = Y_val_scaled.cpu().numpy()
    val_mse = float(np.mean((preds_scaled - val_targets) ** 2))

    # Convert back to surviving unit difference (in units, out of 19)
    preds_raw = preds_scaled * y_scale
    mae_units = float(np.mean(np.abs(preds_raw - Y_val_raw)) * defs.N_CELLS)
    pw_acc = pairwise_accuracy(preds_raw, Y_val_raw, num_pairs=num_pairs)
    return val_mse, mae_units, pw_acc


def parse_args(default_model: str = "neuromer") -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Neuromer, RelNeuromer, HexGNN, or HexHybrid on 1M battle mock dataset"
    )
    p.add_argument(
        "--model",
        type=str,
        choices=("neuromer", "rel_neuromer", "hexgnn", "hybrid"),
        default=default_model,
    )
    p.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data" / "battle_1m_ranged"))
    p.add_argument("--n-samples", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-datagen", action="store_true")

    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Fraction of the training split to use (0 < f <= 1.0); val split stays unchanged",
    )
    p.add_argument("--scale-quantile", type=float, default=0.98)

    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=0, help="0 = model default (4 neuromer, 8 rel/hybrid)")
    p.add_argument("--d-edge", type=int, default=0, help="0 = model default (96 hexgnn, 48 hybrid)")
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.10)

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)

    p.add_argument("--test-samples", type=int, default=30_000)
    p.add_argument("--test-pairs", type=int, default=50_000)
    p.add_argument("--run-dir", type=str, default="")
    p.add_argument("--no-gpu-preload", action="store_true")
    p.add_argument("--no-progress-bar", action="store_true")
    return p.parse_args()


def resolve_model_hparams(args: argparse.Namespace) -> None:
    if args.nhead <= 0:
        args.nhead = 8 if args.model in ("rel_neuromer", "hybrid") else 4
    if args.d_edge <= 0:
        args.d_edge = 48 if args.model == "hybrid" else 96


def build_model(args: argparse.Namespace) -> nn.Module:
    if args.model == "hexgnn":
        return HexGNN(
            input_dim=encode_v2.FEATURE_DIM,
            num_tiles=defs.N_CELLS,
            d_model=args.d_model,
            d_edge=args.d_edge,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_ff,
            dropout=args.dropout,
        )
    if args.model == "hybrid":
        return HexHybrid(
            input_dim=encode_v2.FEATURE_DIM,
            num_tiles=defs.N_CELLS,
            d_model=args.d_model,
            d_edge=args.d_edge,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_ff,
            dropout=args.dropout,
        )
    if args.model == "rel_neuromer":
        return RelNeuromer(
            input_dim=encode_v2.FEATURE_DIM,
            num_tiles=defs.N_CELLS,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_ff,
            dropout=args.dropout,
        )
    return Neuromer(
        input_dim=encode_v2.FEATURE_DIM,
        num_tiles=defs.N_CELLS,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_ff,
        dropout=args.dropout,
    )


def main(default_model: str = "neuromer") -> None:
    args = parse_args(default_model=default_model)
    resolve_model_hparams(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else PROJECT_ROOT / "runs" / f"battle_mock_{args.model}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = TeeLogger(run_dir / "train.log")

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if (use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None

        logger.log("=" * 78)
        logger.log(f"{args.model.upper()} Battle Mock Training | run_dir = {run_dir.resolve()}")
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.log(
                f"Device: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM) | AMP: {amp_dtype}"
            )
        else:
            logger.log("Device: CPU")
        if args.model == "hexgnn":
            logger.log(
                f"Model: HexGNN(d_model={args.d_model}, d_edge={args.d_edge}, "
                f"layers={args.num_layers}, ff={args.dim_ff}, dropout={args.dropout})"
            )
        elif args.model == "hybrid":
            logger.log(
                f"Model: HexHybrid(d_model={args.d_model}, d_edge={args.d_edge}, nhead={args.nhead}, "
                f"layers={args.num_layers}, ff={args.dim_ff}, dropout={args.dropout})"
            )
        elif args.model == "rel_neuromer":
            logger.log(
                f"Model: RelNeuromer(d_model={args.d_model}, nhead={args.nhead}, "
                f"layers={args.num_layers}, ff={args.dim_ff}, dropout={args.dropout})"
            )
        else:
            logger.log(
                f"Model: Neuromer(d_model={args.d_model}, nhead={args.nhead}, "
                f"layers={args.num_layers}, ff={args.dim_ff}, dropout={args.dropout})"
            )
        logger.log(
            f"Train: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}, "
            f"wd={args.weight_decay}, samples={args.n_samples:,}"
        )
        logger.log("=" * 78)

        # 1. Load or generate dataset
        X_np, Y_raw_np, data_meta = ensure_dataset(
            args.data_dir,
            n_samples=args.n_samples,
            seed=args.seed,
            force=args.force_datagen,
        )
        n_total = len(Y_raw_np)
        split_idx = int((1.0 - args.val_ratio) * n_total)
        if not (0.0 < args.train_fraction <= 1.0):
            raise ValueError(f"--train-fraction must be in (0, 1], got {args.train_fraction}")
        train_count = max(1, int(split_idx * args.train_fraction))

        X_train_np = X_np[:train_count]
        Y_train_raw = Y_raw_np[:train_count]
        X_val_np = X_np[split_idx:]
        Y_val_raw = Y_raw_np[split_idx:]

        # 2. Symmetric quantile target scaling fitted strictly on train split
        y_scale = float(np.quantile(np.abs(Y_train_raw), args.scale_quantile))
        if y_scale <= 0.0:
            y_scale = 1.0
        Y_train_scaled_np = (Y_train_raw / y_scale).astype(np.float32)
        Y_val_scaled_np = (Y_val_raw / y_scale).astype(np.float32)

        in_unit_range = float(np.mean(np.abs(Y_train_scaled_np) <= 1.0) * 100.0)
        logger.log(
            f"[target] raw: mean={np.mean(Y_train_raw):.5f}, std={np.std(Y_train_raw):.5f}, "
            f"range=[{np.min(Y_train_raw):.4f}, {np.max(Y_train_raw):.4f}]"
        )
        logger.log(
            f"[target] symmetric q{int(args.scale_quantile * 100)} scale={y_scale:.5f} -> "
            f"scaled: std={np.std(Y_train_scaled_np):.4f}, "
            f"range=[{np.min(Y_train_scaled_np):.3f}, {np.max(Y_train_scaled_np):.3f}], "
            f"in [-1,1]={in_unit_range:.2f}%"
        )

        # 3. Tensors (preload to VRAM if it easily fits for maximum throughput)
        X_train_t = torch.from_numpy(np.ascontiguousarray(X_train_np))
        Y_train_t = torch.from_numpy(np.ascontiguousarray(Y_train_scaled_np))
        X_val_t = torch.from_numpy(np.ascontiguousarray(X_val_np))
        Y_val_t = torch.from_numpy(np.ascontiguousarray(Y_val_scaled_np))

        preloaded = False
        if device.type == "cuda" and not args.no_gpu_preload:
            free_bytes, _ = torch.cuda.mem_get_info()
            needed_bytes = (X_train_t.nbytes + Y_train_t.nbytes + X_val_t.nbytes + Y_val_t.nbytes)
            if needed_bytes * 2.5 < free_bytes:
                X_train_t = X_train_t.to(device)
                Y_train_t = Y_train_t.to(device)
                X_val_t = X_val_t.to(device)
                Y_val_t = Y_val_t.to(device)
                preloaded = True
        logger.log(
            f"[data] train={train_count:,} ({args.train_fraction * 100:.1f}% of {split_idx:,}), "
            f"val={n_total - split_idx:,}, gpu_preloaded={preloaded}"
        )

        # 4. Model, optimizer, scheduler
        model = build_model(args).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.log(f"[model] trainable parameters: {n_params:,}")

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )

        config = {
            "args": vars(args),
            "data_meta": data_meta,
            "y_scale": y_scale,
            "n_params": n_params,
            "input_dim": encode_v2.FEATURE_DIM,
            "num_tiles": defs.N_CELLS,
        }
        with (run_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        metrics_path = run_dir / "metrics.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["epoch", "train_mse", "val_mse", "val_mae_units", "val_pairwise_acc", "lr", "epoch_sec", "elapsed_sec"]
            )

        # 5. Training loop
        gen = torch.Generator(device=X_train_t.device)
        gen.manual_seed(args.seed + 100)

        best_val_mse = float("inf")
        best_epoch = 0
        best_ckpt_path = run_dir / "best.pt"
        train_start = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            ep_start = time.perf_counter()
            lr_now = optimizer.param_groups[0]["lr"]

            train_mse = train_one_epoch(
                model=model,
                X_train=X_train_t,
                Y_train=Y_train_t,
                optimizer=optimizer,
                criterion=criterion,
                batch_size=args.batch_size,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                scaler=scaler,
                gen=gen,
                show_progress=not args.no_progress_bar,
            )
            scheduler.step()

            val_mse, val_mae_units, val_pw = evaluate_val(
                model=model,
                X_val=X_val_t,
                Y_val_scaled=Y_val_t,
                Y_val_raw=Y_val_raw,
                y_scale=y_scale,
                batch_size=args.eval_batch_size,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )

            ep_sec = time.perf_counter() - ep_start
            elapsed = time.perf_counter() - train_start
            eta = (elapsed / epoch) * (args.epochs - epoch)

            marker = ""
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                marker = " *best"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "y_scale": y_scale,
                        "epoch": epoch,
                        "val_mse": val_mse,
                        "val_mae_units": val_mae_units,
                        "val_pairwise_acc": val_pw,
                    },
                    best_ckpt_path,
                )

            logger.log(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] "
                f"train_mse={train_mse:.5f} | val_mse={val_mse:.5f} | "
                f"val_mae={val_mae_units:.3f}u | val_pw={val_pw:5.2f}% | "
                f"lr={lr_now:.2e} | {ep_sec:.1f}s (ETA {eta:.0f}s){marker}"
            )

            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        epoch,
                        f"{train_mse:.6f}",
                        f"{val_mse:.6f}",
                        f"{val_mae_units:.4f}",
                        f"{val_pw:.3f}",
                        f"{lr_now:.6e}",
                        f"{ep_sec:.2f}",
                        f"{elapsed:.2f}",
                    ]
                )

        # 6. Final independent test evaluation using best checkpoint
        logger.log("-" * 78)
        logger.log(f"[test] Loading best checkpoint from epoch {best_epoch} ({best_ckpt_path})")
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        test_seed = args.seed + 999_999
        X_test_np, Y_test_raw = generate_battle_samples(args.test_samples, test_seed)
        X_test_t = torch.from_numpy(X_test_np)
        preds_scaled = predict_batched(
            model, X_test_t, args.eval_batch_size, device, use_amp, amp_dtype
        )
        preds_raw = preds_scaled * y_scale
        test_mse_scaled = float(np.mean((preds_scaled - (Y_test_raw / y_scale)) ** 2))
        test_mae_units = float(np.mean(np.abs(preds_raw - Y_test_raw)) * defs.N_CELLS)
        test_pw = pairwise_accuracy(preds_raw, Y_test_raw, num_pairs=args.test_pairs, seed=test_seed)

        logger.log(
            f"[test] Fresh {args.test_samples:,} battles -> "
            f"scaled_mse={test_mse_scaled:.5f} | mae={test_mae_units:.3f} units | "
            f"pairwise_acc={test_pw:.2f}% ({args.test_pairs:,} pairs)"
        )
        logger.log(f"[done] Total time: {time.perf_counter() - train_start:.1f}s | Log: {run_dir / 'train.log'}")
        logger.log("=" * 78)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
