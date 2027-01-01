"""
nhex.models.compat: Checkpoint metadata & strict compatibility verification.

Produces a deterministic fingerprint of the current Engine + Encoder + Tile tables
(`engine_metadata()`) and verifies any `.pt` checkpoint against the running build:
  * Hard checks (block loading): layout_version, TILE_FEAT_DIM, GLOBAL_FEAT_DIM,
    POLICY_SIZE, N_DECK_TYPES, and exact state_dict tensor shapes & keys.
  * Soft check (warning only): `tiles_sha256` hash over all frozen tile/army tables,
    alerting the user when tile orientations/stats were edited since training.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .. import defs, tiles
from ..encode import full as encode_full
from .hex_hybrid_net import HexHybridNet

SCHEMA_VERSION = 1


def compute_tiles_sha256() -> str:
    """Short 16-hex-char SHA-256 fingerprint of all frozen tile & army tables."""
    h = hashlib.sha256()
    h.update(f"layout={defs.LAYOUT_VERSION};types={defs.N_TILE_TYPES};deck={defs.DECK_LEN};".encode("utf-8"))
    for name in tiles.TILE_NAMES:
        h.update(name.encode("utf-8") + b"\0")
    for arr in (
        tiles.HP,
        tiles.CATEGORY,
        tiles.TOKEN_KIND,
        tiles.IS_MOBILE,
        tiles.IS_CLOWN,
        tiles.IS_RECON,
        tiles.INIT_MASK,
        tiles.ATTACK_ROT,
        tiles.RANGED_ROT,
        tiles.PIERCING_ROT,
        tiles.NET_ROT,
        tiles.SHIELD_ROT,
        tiles.MOD_MELEE_ROT,
        tiles.MOD_RANGED_ROT,
        tiles.MOD_INIT_ROT,
        tiles.MOD_TRANSPORT_ROT,
        tiles.MOD_MEDIC_ROT,
        tiles.MOD_QM_ROT,
        tiles.MOD_EXTRA_ACT_ROT,
        tiles.MOD_ENEMY_INIT_ROT,
        tiles.MOD_SCOPER_ROT,
        tiles.ARMY_HQ,
        tiles.ARMY_DECK_COUNTS,
    ):
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def infer_arch_version(sd: dict[str, Any]) -> int:
    """Infer HexHybridNet `arch_version` (1..4) from state_dict keys."""
    if "board_tactical_embedding.0.weight" in sd:
        return 4
    if "battle_surv_head.0.weight" in sd:
        return 3
    if "tile_embedding.0.weight" in sd:
        return 2
    return 1


def infer_arch_flags(sd: dict[str, Any], arch_ver: int) -> dict[str, bool]:
    """Infer optional architecture flags directly from state_dict keys."""
    return {
        "use_cyclic_policy": "place_hand_sides.weight" in sd,
    }


def engine_metadata() -> dict[str, Any]:
    """Metadata dict embedded inside every newly saved HexHybridNet checkpoint."""
    return {
        "schema_version": SCHEMA_VERSION,
        "layout_version": int(defs.LAYOUT_VERSION),
        "state_len": int(defs.STATE_LEN),
        "tile_feat_dim": int(encode_full.TILE_FEAT_DIM),
        "global_feat_dim": int(encode_full.GLOBAL_FEAT_DIM),
        "board_tactical_dim": int(encode_full.BOARD_TACTICAL_DIM),
        "global_tactical_dim": int(encode_full.GLOBAL_TACTICAL_DIM),
        "policy_size": int(encode_full.POLICY_SIZE),
        "n_deck_types": int(encode_full.N_DECK_TYPES),
        "n_armies": int(defs.N_ARMIES),
        "armies": list(tiles.ARMY_NAMES),
        "tiles_sha256": compute_tiles_sha256(),
    }


@dataclass
class CheckpointReport:
    path: Path
    compatible: bool
    tiles_hash_match: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    iteration: Any = "?"
    model_config: dict[str, Any] = field(default_factory=dict)
    engine_meta: dict[str, Any] = field(default_factory=dict)
    n_params: int = 0

    def summary_line(self) -> str:
        if not self.compatible:
            return f"NIEZGODNY: {'; '.join(self.errors)}"
        base = (
            f"ZGODNY (v{self.model_config.get('arch_version', '?')}, iter={self.iteration}, "
            f"params={self.n_params:,}, d={self.model_config.get('d_model', 96)}, L={self.model_config.get('num_layers', 4)})"
        )
        if self.warnings:
            return f"{base} [UWAGA: {'; '.join(self.warnings)}]"
        return base


def inspect_checkpoint(path: str | Path) -> CheckpointReport:
    """
    Safely load and validate a `.pt` checkpoint on CPU against the current
    engine, encoder, tile tables, and HexHybridNet architecture.
    """
    p = Path(path)
    cur = engine_metadata()

    if not p.exists():
        return CheckpointReport(p, False, False, errors=[f"Plik nie istnieje: {p}"])
    if not p.is_file():
        return CheckpointReport(p, False, False, errors=[f"Ścieżka nie jest plikiem: {p}"])

    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:
        return CheckpointReport(p, False, False, errors=[f"Nie można odczytać pliku .pt: {exc}"])

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        return CheckpointReport(
            p, False, False, errors=["Brak klucza 'model_state_dict' (nie jest to checkpoint HexHybridNet)."]
        )

    sd = ckpt["model_state_dict"]
    cfg = ckpt.get("model_config", {}) or {}
    meta = ckpt.get("engine_meta", {}) or {}
    iteration = ckpt.get("iteration", "?")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Metadata checks (when present)
    if meta:
        for key, label in (
            ("layout_version", "LAYOUT_VERSION"),
            ("tile_feat_dim", "TILE_FEAT_DIM"),
            ("global_feat_dim", "GLOBAL_FEAT_DIM"),
            ("policy_size", "POLICY_SIZE"),
            ("n_deck_types", "N_DECK_TYPES"),
        ):
            if key in meta and int(meta[key]) != int(cur[key]):
                errors.append(f"{label}: plik={meta[key]} != silnik={cur[key]}")
        saved_hash = meta.get("tiles_sha256")
        tiles_hash_match = (saved_hash == cur["tiles_sha256"])
        if saved_hash and not tiles_hash_match:
            warnings.append(
                f"zmienione kafelki w tiles.py (hash pliku={saved_hash} != obecny={cur['tiles_sha256']})"
            )
    else:
        tiles_hash_match = False
        warnings.append("brak engine_meta (starszy format checkpointu)")

    # 2. Direct tensor-shape inspection (catches legacy checkpoints even without engine_meta)
    inferred_arch = infer_arch_version(sd)
    arch_ver = int(cfg.get("arch_version", inferred_arch))
    inferred_flags = infer_arch_flags(sd, arch_ver)
    use_cyclic = bool(cfg.get("use_cyclic_policy", inferred_flags["use_cyclic_policy"]))
    w_tile = sd.get("tile_embedding.0.weight") if arch_ver >= 2 else sd.get("tile_embedding.weight")
    if w_tile is None:
        errors.append("brak wagi 'tile_embedding'")
    elif int(w_tile.shape[1]) != cur["tile_feat_dim"]:
        errors.append(
            f"TILE_FEAT_DIM w wagach={int(w_tile.shape[1])} != silnik={cur['tile_feat_dim']}"
        )

    w_glob = sd.get("global_embedding.0.weight")
    if w_glob is None:
        errors.append("brak wagi 'global_embedding.0.weight'")
    elif int(w_glob.shape[1]) != cur["global_feat_dim"]:
        errors.append(
            f"GLOBAL_FEAT_DIM w wagach={int(w_glob.shape[1])} != silnik={cur['global_feat_dim']}"
        )

    if arch_ver >= 4:
        w_bt = sd.get("board_tactical_embedding.0.weight")
        if w_bt is None:
            errors.append("brak wagi 'board_tactical_embedding.0.weight' dla arch_version >= 4")
        elif int(w_bt.shape[1]) != cur["board_tactical_dim"]:
            errors.append(
                f"BOARD_TACTICAL_DIM w wagach={int(w_bt.shape[1])} != silnik={cur['board_tactical_dim']}"
            )
        w_gt = sd.get("global_tactical_embedding.0.weight")
        if w_gt is None:
            errors.append("brak wagi 'global_tactical_embedding.0.weight' dla arch_version >= 4")
        elif int(w_gt.shape[1]) != cur["global_tactical_dim"]:
            errors.append(
                f"GLOBAL_TACTICAL_DIM w wagach={int(w_gt.shape[1])} != silnik={cur['global_tactical_dim']}"
            )

    has_move = ("move_rot_head.0.weight" in sd) if arch_ver >= 2 else ("move_head.0.weight" in sd)
    if "cell_head.0.weight" not in sd or not has_move:
        errors.append(
            f"brak nowych głowic cell_head/move_head (stara polityka != POLICY_SIZE={cur['policy_size']})"
        )

    # 3. Strict dry-run load into fresh CPU HexHybridNet to catch any hidden shape/key mismatch
    n_params = 0
    if not errors:
        try:
            dummy = HexHybridNet(
                d_model=cfg.get("d_model", 96),
                d_edge=cfg.get("d_edge", 36),
                nhead=cfg.get("nhead", 6),
                num_layers=cfg.get("num_layers", 4),
                dim_feedforward=cfg.get("dim_feedforward", 192),
                d_policy_pair=cfg.get("d_policy_pair", 48),
                dropout=cfg.get("dropout", 0.05),
                value_dropout=cfg.get("value_dropout", 0.25 if arch_ver >= 2 else 0.10),
                arch_version=arch_ver,
                use_cyclic_policy=use_cyclic,
            )
            dummy.load_state_dict(sd, strict=True)
            n_params = sum(t.numel() for t in dummy.parameters())
        except Exception as exc:
            errors.append(f"niezgodny state_dict: {exc}")

    return CheckpointReport(
        path=p,
        compatible=(len(errors) == 0),
        tiles_hash_match=tiles_hash_match,
        errors=errors,
        warnings=warnings,
        iteration=iteration,
        model_config=cfg,
        engine_meta=meta,
        n_params=n_params,
    )
