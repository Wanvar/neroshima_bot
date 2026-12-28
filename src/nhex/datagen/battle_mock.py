"""
nhex.datagen.battle_mock: fast parallel Numba generator for random 19/19 unit
battle datasets using the new nhex engine and encode.v2 features.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from .. import defs
from ..encode import v2 as encode_v2
from ..engine import battle, rng
from ..tiles import ROT_PERIOD, UNIT_TYPES

DATASET_FORMAT = "battle_mock_v2_ranged_piercing"


@njit(cache=True, nogil=True, parallel=True)
def generate_battle_samples(n_samples: int, seed: int, hp_scale: float = encode_v2.MAX_UNIT_HP):
    """
    Generate `n_samples` full 19/19 boards populated alternately (10 vs 9) from
    UNIT_TYPES, encode each pre-battle board with encode.v2, run battle.battle,
    and record target `(p1_alive - p2_alive) / 19.0`.

    Deterministic with respect to `(n_samples, seed)` regardless of CPU thread count.
    """
    X = np.empty((n_samples, defs.N_CELLS, encode_v2.FEATURE_DIM), dtype=np.float32)
    Y = np.empty(n_samples, dtype=np.float32)

    n_units = len(UNIT_TYPES)
    base_seed = np.uint64(seed)

    for i in prange(n_samples):
        s = np.empty(1, dtype=np.uint64)
        sample_seed = base_seed ^ (np.uint64(i + 1) * np.uint64(0x9E3779B97F4A7C15))
        rng.init(s, sample_seed)

        cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
        order = np.empty(defs.N_CELLS, dtype=np.int8)
        for c in range(defs.N_CELLS):
            order[c] = c
        rng.shuffle(order, 0, defs.N_CELLS, s)

        first = defs.OWNER_P1 + rng.below(s, defs.N_PLAYERS)
        second = 3 - first

        for k in range(defs.N_CELLS):
            c = order[k]
            owner = first if (k & 1) == 0 else second
            t = UNIT_TYPES[rng.below(s, n_units)]
            rot = rng.below(s, ROT_PERIOD[t])
            cells[c, defs.COL_TYPE] = t
            cells[c, defs.COL_OWNER] = owner
            cells[c, defs.COL_ROT] = rot
            cells[c, defs.COL_DMG] = 0

        encode_v2.encode_single_board(cells, X[i], hp_scale)

        alive = np.empty(defs.N_CELLS, dtype=np.int8)
        dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
        score, _ = battle.battle(cells, alive, dummy_log, 0)
        Y[i] = score

    return X, Y


def save_dataset(out_dir: str | Path, X: np.ndarray, Y: np.ndarray, meta: dict) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(out_path / "X.npy", X)
    np.save(out_path / "Y.npy", Y)
    with (out_path / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_path


def load_dataset(data_dir: str | Path, mmap: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    path = Path(data_dir)
    mode = "r" if mmap else None
    X = np.load(path / "X.npy", mmap_mode=mode)
    Y = np.load(path / "Y.npy", mmap_mode=mode)
    with (path / "meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return X, Y, meta


def ensure_dataset(
    data_dir: str | Path,
    n_samples: int = 1_000_000,
    seed: int = 42,
    hp_scale: float = encode_v2.MAX_UNIT_HP,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    path = Path(data_dir)
    meta_file = path / "meta.json"
    if not force and meta_file.exists() and (path / "X.npy").exists() and (path / "Y.npy").exists():
        with meta_file.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if (
            meta.get("format") == DATASET_FORMAT
            and meta.get("layout_version") == defs.LAYOUT_VERSION
            and meta.get("n_samples") == n_samples
            and meta.get("seed") == seed
            and meta.get("feature_dim") == encode_v2.FEATURE_DIM
            and abs(float(meta.get("hp_scale", -1.0)) - float(hp_scale)) < 1e-6
        ):
            t0 = time.perf_counter()
            X, Y, meta = load_dataset(path)
            dt = time.perf_counter() - t0
            print(f"[datagen] Loaded cached dataset from {path} ({n_samples:,} samples) in {dt:.2f}s", flush=True)
            return X, Y, meta

    print(f"[datagen] Generating {n_samples:,} random 19/19 unit battles (seed={seed})...", flush=True)
    # Warmup JIT on tiny batch so generation timing reflects pure compute
    generate_battle_samples(16, seed, hp_scale)
    t0 = time.perf_counter()
    X, Y = generate_battle_samples(n_samples, seed, hp_scale)
    gen_sec = time.perf_counter() - t0

    meta = {
        "format": DATASET_FORMAT,
        "layout_version": defs.LAYOUT_VERSION,
        "n_samples": int(n_samples),
        "seed": int(seed),
        "n_cells": defs.N_CELLS,
        "feature_dim": encode_v2.FEATURE_DIM,
        "hp_scale": float(hp_scale),
        "max_attack": float(encode_v2.MAX_ATTACK),
        "y_raw_mean": float(np.mean(Y)),
        "y_raw_std": float(np.std(Y)),
        "y_raw_min": float(np.min(Y)),
        "y_raw_max": float(np.max(Y)),
        "generation_sec": round(gen_sec, 3),
    }

    t1 = time.perf_counter()
    save_dataset(path, X, Y, meta)
    save_sec = time.perf_counter() - t1
    print(
        f"[datagen] Done in {gen_sec:.2f}s ({n_samples / max(gen_sec, 1e-6):,.0f} battles/s), "
        f"saved to {path} in {save_sec:.2f}s",
        flush=True,
    )
    print(
        f"[datagen] Raw Y stats: mean={meta['y_raw_mean']:.5f}, std={meta['y_raw_std']:.5f}, "
        f"min={meta['y_raw_min']:.4f}, max={meta['y_raw_max']:.4f}",
        flush=True,
    )
    return X, Y, meta


def main():
    parser = argparse.ArgumentParser(description="Generate mock 19/19 unit battle dataset")
    parser.add_argument("--out", type=str, default="data/battle_1m_ranged", help="Output directory")
    parser.add_argument("--n", type=int, default=1_000_000, help="Number of random boards")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--force", action="store_true", help="Regenerate even if cache exists")
    args = parser.parse_args()

    ensure_dataset(args.out, n_samples=args.n, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
