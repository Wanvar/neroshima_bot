"""
nhex.train.shards: KataGo/Lc0-style immutable per-iteration self-play shard storage
and sublinear power-law training window sizing.

Design
------
* Each self-play iteration saves ONLY its newly generated samples to a compact,
  compressed, immutable `.npz` shard (`shards/iter_0001.npz`, ~2.5-3.5 MB for
  192 games / ~17.5k samples):
    - `states`      : int8[N, STATE_LEN]
    - `wdl`         : int8[N]
    - `hq_hp`       : float16[N, 2]
    - `policy_mask` : uint8[N]
    - `pol_indices` : int32[M]  (only samples where policy_mask > 0, ~25%)
    - `pol_values`  : float16[M, POLICY_SIZE] (zlib-compressed sparse probs)
    - `meta_json`   : JSON with format, iteration, counts, and `engine_metadata()`
* `legal_masks` are NOT stored on disk (recomputed via fast Numba JIT on load).
* Dynamic growing window (KataGo power law, alpha=0.75):
    W(N) = min(max_window, round(min_window * (max(N, min_window) / min_window) ** alpha))
  Starts small early in training to quickly evict weak initial games, then
  expands smoothly to `max_window` for broad late-stage diversity.
* Shards can be directly reused to warm-start / distill new or larger models
  (with strict `LAYOUT_VERSION` / dimension checks and `tiles_sha256` warning/guard).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .. import defs
from ..encode import full as encode_full
from ..models.compat import engine_metadata

SHARD_FORMAT = "nhex_shard_v1"
_SHARD_RE = re.compile(r"^iter_(\d+)\.npz$")


def katago_window_size(
    total_samples: int,
    min_window: int = 120_000,
    max_window: int = 500_000,
    alpha: float = 0.75,
) -> int:
    """
    KataGo-style sublinear growing training window W(N):
      * While total_samples <= min_window -> returns min_window (uses all available)
      * As total_samples grows -> expands smoothly as min_window * (N / min_window)^alpha
      * Caps at max_window.
    """
    lo = max(1, min(int(min_window), int(max_window)))
    hi = max(lo, int(max_window))
    n = max(lo, int(total_samples))
    if alpha <= 0.0 or lo >= hi:
        return hi
    w = int(round(lo * ((float(n) / float(lo)) ** float(alpha))))
    return max(lo, min(hi, w))


def shard_path_for_iter(shards_dir: str | Path, iteration: int) -> Path:
    return Path(shards_dir) / f"iter_{int(iteration):04d}.npz"


def list_shards(
    shards_dir: str | Path,
    min_iter: int | None = None,
    max_iter: int | None = None,
) -> list[tuple[int, Path]]:
    """Return sorted list of `(iteration, path)` matching `iter_XXXX.npz`."""
    root = Path(shards_dir)
    if not root.exists():
        return []
    found: list[tuple[int, Path]] = []
    for p in root.iterdir():
        if not p.is_file():
            continue
        m = _SHARD_RE.match(p.name)
        if not m:
            continue
        it = int(m.group(1))
        if min_iter is not None and it < min_iter:
            continue
        if max_iter is not None and it > max_iter:
            continue
        found.append((it, p))
    found.sort(key=lambda x: x[0])
    return found


def save_shard(
    shards_dir: str | Path,
    iteration: int,
    states: np.ndarray,
    policies: np.ndarray,
    wdl: np.ndarray,
    hq_hp: np.ndarray,
    policy_mask: np.ndarray,
    extra_meta: dict[str, Any] | None = None,
    short_term_v: np.ndarray | None = None,
    opp_next_act: np.ndarray | None = None,
    opp_next_valid: np.ndarray | None = None,
    td_returns: np.ndarray | None = None,
) -> Path:
    """Atomically write one compressed self-play iteration shard (v1 + optional v3 aux)."""
    root = Path(shards_dir)
    root.mkdir(parents=True, exist_ok=True)
    out_path = shard_path_for_iter(root, iteration)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.npz")

    pm_bool = np.asarray(policy_mask) > 0.5
    pol_indices = np.flatnonzero(pm_bool).astype(np.int32)
    pol_values = np.asarray(policies[pol_indices], dtype=np.float16)

    meta: dict[str, Any] = {
        "format": SHARD_FORMAT,
        "iteration": int(iteration),
        "n_samples": int(len(states)),
        "n_policy_samples": int(len(pol_indices)),
        "has_aux_targets": bool(short_term_v is not None and opp_next_act is not None),
        "engine_meta": engine_metadata(),
    }
    if extra_meta:
        meta["extra"] = extra_meta

    payload: dict[str, Any] = {
        "states": np.asarray(states, dtype=np.int8),
        "wdl": np.asarray(wdl, dtype=np.int8),
        "hq_hp": np.asarray(hq_hp, dtype=np.float16),
        "policy_mask": pm_bool.astype(np.uint8),
        "pol_indices": pol_indices,
        "pol_values": pol_values,
        "meta_json": np.array(json.dumps(meta), dtype=object),
    }
    if short_term_v is not None:
        payload["short_term_v"] = np.asarray(short_term_v, dtype=np.float16)
    if opp_next_act is not None:
        payload["opp_next_act"] = np.asarray(opp_next_act, dtype=np.int16)
    if opp_next_valid is not None:
        payload["opp_next_valid"] = np.asarray(opp_next_valid, dtype=np.uint8)
    if td_returns is not None:
        payload["td_returns"] = np.asarray(td_returns, dtype=np.float16)

    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(out_path)
    return out_path


def verify_shard_meta(meta: dict[str, Any], path: Path, strict_tiles_hash: bool = False) -> list[str]:
    """Verify shard engine metadata against the current build; returns warnings."""
    cur = engine_metadata()
    em = meta.get("engine_meta", {})
    errors: list[str] = []
    warnings: list[str] = []
    if meta.get("format") != SHARD_FORMAT:
        errors.append(f"nieznany format shardu: {meta.get('format')}")
    for key, label in (
        ("layout_version", "LAYOUT_VERSION"),
        ("state_len", "STATE_LEN"),
        ("policy_size", "POLICY_SIZE"),
        ("n_armies", "N_ARMIES"),
    ):
        if int(em.get(key, -1)) != int(cur[key]):
            errors.append(f"{label}: shard={em.get(key)} != silnik={cur[key]}")
    saved_hash = em.get("tiles_sha256")
    if saved_hash != cur["tiles_sha256"]:
        msg = f"{path.name}: tiles_sha256 różni się (shard={saved_hash} != obecny={cur['tiles_sha256']})"
        if strict_tiles_hash:
            errors.append(msg)
        else:
            warnings.append(msg)
    if errors:
        raise ValueError(f"Niezgodny shard {path}: " + "; ".join(errors))
    return warnings


def load_shard(
    path: str | Path,
    strict_tiles_hash: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[str]]:
    """Load and verify a single `.npz` shard, reconstructing dense policy float32 arrays."""
    p = Path(path)
    with np.load(p, allow_pickle=True) as data:
        meta = json.loads(str(data["meta_json"].item()))
        warnings = verify_shard_meta(meta, p, strict_tiles_hash=strict_tiles_hash)

        states = np.asarray(data["states"], dtype=np.int8)
        wdl = np.asarray(data["wdl"], dtype=np.int8)
        hq_hp = np.asarray(data["hq_hp"], dtype=np.float32)
        policy_mask = np.asarray(data["policy_mask"], dtype=np.float32)
        pol_indices = np.asarray(data["pol_indices"], dtype=np.int64)
        pol_values = np.asarray(data["pol_values"], dtype=np.float32)
        has_st = "short_term_v" in data.files
        short_term_v = np.asarray(data["short_term_v"], dtype=np.float32) if has_st else None
        opp_next_act = np.asarray(data["opp_next_act"], dtype=np.int16) if "opp_next_act" in data.files else None
        opp_next_valid = np.asarray(data["opp_next_valid"], dtype=np.uint8) if "opp_next_valid" in data.files else None
        td_returns = np.asarray(data["td_returns"], dtype=np.float32) if "td_returns" in data.files else None

    n = len(states)
    policies = np.zeros((n, encode_full.POLICY_SIZE), dtype=np.float32)
    if len(pol_indices) > 0:
        # Renormalize float16 rounding drift safely
        vals = np.clip(pol_values, 0.0, None)
        row_sum = vals.sum(axis=-1, keepdims=True)
        good = row_sum[:, 0] > 1e-6
        vals[good] /= row_sum[good]
        policies[pol_indices] = vals

    if short_term_v is None:
        # Backward-compat fallback for v1 shards: terminal z in [-1, 1]
        short_term_v = np.where(wdl == 0, 1.0, np.where(wdl == 2, -1.0, 0.0)).astype(np.float32)
    if opp_next_act is None or opp_next_valid is None:
        opp_next_act = np.full(n, -1, dtype=np.int16)
        opp_next_valid = np.zeros(n, dtype=np.uint8)
    if td_returns is None:
        td_returns = np.where(wdl == 0, 1.0, np.where(wdl == 2, -1.0, 0.0)).astype(np.float32)

    arrays = {
        "states": states,
        "policies": policies,
        "wdl": wdl,
        "hq_hp": hq_hp,
        "policy_mask": policy_mask,
        "short_term_v": short_term_v,
        "opp_next_act": opp_next_act,
        "opp_next_valid": opp_next_valid,
        "td_returns": td_returns,
    }
    return arrays, meta, warnings


def load_shards_concat(
    shards_dir: str | Path,
    min_iter: int | None = None,
    max_iter: int | None = None,
    max_samples_tail: int | None = None,
    strict_tiles_hash: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[str]]:
    """
    Load multiple shards from `shards_dir` in chronological order.
    If `max_samples_tail` is set, loads newest shards backwards until at least
    `max_samples_tail` samples are collected, then trims to the newest `max_samples_tail`
    samples while preserving chronological order (oldest -> newest).
    """
    entries = list_shards(shards_dir, min_iter=min_iter, max_iter=max_iter)
    if not entries:
        raise FileNotFoundError(
            f"Nie znaleziono żadnych shardów iter_XXXX.npz w {shards_dir} "
            f"(min_iter={min_iter}, max_iter={max_iter})"
        )

    all_warnings: list[str] = []
    chosen_chunks: list[dict[str, np.ndarray]] = []
    chosen_iters: list[int] = []
    total_loaded = 0

    if max_samples_tail is not None and max_samples_tail > 0:
        for it, p in reversed(entries):
            arrs, _, warns = load_shard(p, strict_tiles_hash=strict_tiles_hash)
            all_warnings.extend(warns)
            chosen_chunks.append(arrs)
            chosen_iters.append(it)
            total_loaded += len(arrs["states"])
            if total_loaded >= max_samples_tail:
                break
        chosen_chunks.reverse()
        chosen_iters.reverse()
    else:
        for it, p in entries:
            arrs, _, warns = load_shard(p, strict_tiles_hash=strict_tiles_hash)
            all_warnings.extend(warns)
            chosen_chunks.append(arrs)
            chosen_iters.append(it)
            total_loaded += len(arrs["states"])

    out = {
        k: np.concatenate([c[k] for c in chosen_chunks], axis=0)
        for k in ("states", "policies", "wdl", "hq_hp", "policy_mask", "short_term_v", "opp_next_act", "opp_next_valid", "td_returns")
    }
    if max_samples_tail is not None and len(out["states"]) > max_samples_tail:
        cut = len(out["states"]) - max_samples_tail
        out = {k: np.ascontiguousarray(v[cut:]) for k, v in out.items()}

    summary = {
        "n_shards": len(chosen_iters),
        "iter_min": int(chosen_iters[0]),
        "iter_max": int(chosen_iters[-1]),
        "n_samples": int(len(out["states"])),
        "n_policy_samples": int((out["policy_mask"] > 0.5).sum()),
    }
    return out, summary, all_warnings
