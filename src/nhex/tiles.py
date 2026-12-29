"""
nhex.tiles: Engine v3 tile catalog & army definitions -> frozen NumPy tables.

Single source of truth for every tile type across all armies (Hegemony & Borgo).
Jit code reads only the frozen NumPy arrays below and never sees strings.

Directional convention (rot = 0, clockwise around hex):
  d0 = N (front), d1 = NE, d2 = SE, d3 = S (back), d4 = SW, d5 = NW.
  Front 3 sides  = [1, 1, 0, 0, 0, 1]  (d5, d0, d1)
  Front 2 sides  = [1, 1, 0, 0, 0, 0]  (d0, d1)
  Front 1 side   = [1, 0, 0, 0, 0, 0]  (d0)
  All 6 sides    = [1, 1, 1, 1, 1, 1]

Every directional vector can be edited cleanly in TILE_SPECS below; all *_ROT
tables and ROT_PERIOD are recomputed automatically at import time.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from . import defs

# --------------------------------------------------------------------------- #
# categories & token kinds
# --------------------------------------------------------------------------- #
CAT_NONE = 0     # empty cell, only type 0
CAT_HQ = 1       # placed in SETUP only
CAT_UNIT = 2     # placed on board, fights / nets
CAT_MODULE = 3   # placed on board, provides directional buffs / abilities
CAT_TOKEN = 4    # instant action token, never stays on the board

# Flags (bitmask in FLAGS[t])
NO_FLAG = 0
FLAG_MOBILITY = 1 << 0        # innate 1x/turn Move action (Runner, Assassin)
FLAG_RANGED = 1 << 1
FLAG_PIERCING = 1 << 2
FLAG_NET = 1 << 3
FLAG_SHIELD = 1 << 4
FLAG_MODULE = 1 << 5
FLAG_TRANSPORT = 1 << 6
FLAG_MEDIC = 1 << 7
FLAG_QUARTERMASTER = 1 << 8
FLAG_CLOWN = 1 << 9
FLAG_EXTRA_ACT = 1 << 10
FLAG_ENEMY_INIT = 1 << 11
FLAG_RECON = 1 << 12
FLAG_SCOPER = 1 << 13

_Z = (0, 0, 0, 0, 0, 0)
_ALL6 = (1, 1, 1, 1, 1, 1)
_F1 = (1, 0, 0, 0, 0, 0)          # d0
_F2 = (1, 1, 0, 0, 0, 0)          # d0, d1
_F3 = (1, 1, 0, 0, 0, 1)          # d5, d0, d1 (3 adjacent sides)
_STAR3 = (1, 0, 1, 0, 1, 0)       # d0, d2, d4 (3 alternating star sides)
_SIDE2 = (0, 1, 0, 0, 0, 1)       # d1, d5 (flanking front)
_HK4 = (1, 1, 0, 1, 0, 1)         # d5, d0, d1 (3 adjacent) + d3 (1 opposite)


@dataclass(frozen=True)
class TileSpec:
    name: str
    category: int
    hp: int = 0
    inits: tuple[int, ...] = ()
    melee: tuple[int, ...] = _Z
    ranged: tuple[int, ...] = _Z
    piercing: tuple[int, ...] = _Z
    net: tuple[int, ...] = _Z
    shield: tuple[int, ...] = _Z
    mod_melee: tuple[int, ...] = _Z      # directional +melee bonus
    mod_ranged: tuple[int, ...] = _Z     # directional +ranged bonus
    mod_init: tuple[int, ...] = _Z       # directional +init bonus
    mod_transport: tuple[int, ...] = _Z  # directional Transport connection
    mod_medic: tuple[int, ...] = _Z      # directional Medic connection
    mod_qm: tuple[int, ...] = _Z         # directional Quartermaster connection
    mod_extra_act: tuple[int, ...] = _Z  # directional Mother / Outpost HQ extra attack
    mod_enemy_init: tuple[int, ...] = _Z # directional Saboteur (-1 init to enemies)
    mod_scoper: tuple[int, ...] = _Z     # directional Scoper (hijacks enemy modules)
    mobility: bool = False
    clown: bool = False
    recon_center: bool = False
    token_kind: int = defs.ATOK_NONE     # ATOK_* for CAT_TOKEN


# --------------------------------------------------------------------------- #
# Master tile catalog (ORDER = tile type id, 0..64)
# --------------------------------------------------------------------------- #
TILE_SPECS: list[TileSpec] = [
    # 0: empty
    TileSpec("none", CAT_NONE),

    # 1..6: Shared Instant Action Tokens
    TileSpec("battle",    CAT_TOKEN, token_kind=defs.ATOK_BATTLE),
    TileSpec("move",      CAT_TOKEN, token_kind=defs.ATOK_MOVE),
    TileSpec("sniper",    CAT_TOKEN, token_kind=defs.ATOK_SNIPER),
    TileSpec("push_back", CAT_TOKEN, token_kind=defs.ATOK_PUSH_BACK),
    TileSpec("grenade",   CAT_TOKEN, token_kind=defs.ATOK_GRENADE),
    TileSpec("bomb",      CAT_TOKEN, token_kind=defs.ATOK_BOMB),

    # 7..21: HEGEMONY (1 HQ + 8 warriors + 6 modules)
    TileSpec("heg_hq", CAT_HQ, hp=20, inits=(0,), melee=_ALL6, mod_melee=_ALL6),
    TileSpec("heg_runner", CAT_UNIT, hp=1, inits=(2,), melee=_F1, mobility=True),
    TileSpec("heg_thug", CAT_UNIT, hp=1, inits=(2,), melee=(2, 1, 0, 0, 0, 1)),
    TileSpec("heg_ganger", CAT_UNIT, hp=1, inits=(3,), melee=_F1),
    TileSpec("heg_gladiator", CAT_UNIT, hp=2, inits=(1,), melee=(2, 2, 0, 0, 0, 2), shield=_F3),
    TileSpec("heg_net_fighter", CAT_UNIT, hp=1, inits=(), net=_F1),
    TileSpec("heg_net_master", CAT_UNIT, hp=1, inits=(2,), melee=_F1, net=_SIDE2),
    TileSpec("heg_guard", CAT_UNIT, hp=2, inits=(2,), melee=_F3),
    TileSpec("heg_universal_soldier", CAT_UNIT, hp=1, inits=(3,), melee=_F1, ranged=_F1),
    TileSpec("heg_the_boss", CAT_MODULE, hp=1, mod_melee=_F2, mod_init=_F2),
    TileSpec("heg_officer_1", CAT_MODULE, hp=1, mod_melee=_F2),
    TileSpec("heg_officer_2", CAT_MODULE, hp=1, mod_melee=_F3),
    TileSpec("heg_scout", CAT_MODULE, hp=1, mod_init=_F3),
    TileSpec("heg_transport", CAT_MODULE, hp=1, mod_transport=_ALL6),
    TileSpec("heg_quartermaster", CAT_MODULE, hp=1, mod_qm=_F1),

    # 22..32: BORGO (1 HQ + 6 warriors + 4 modules)
    TileSpec("bor_hq", CAT_HQ, hp=20, inits=(0,), melee=_ALL6, mod_init=_ALL6),
    TileSpec("bor_mutant", CAT_UNIT, hp=1, inits=(2,), melee=_F3),
    TileSpec("bor_claws", CAT_UNIT, hp=1, inits=(3,), melee=_F2),
    TileSpec("bor_super_mutant", CAT_UNIT, hp=2, inits=(2,), melee=(2, 1, 0, 0, 0, 1), shield=_F3),
    TileSpec("bor_net_fighter", CAT_UNIT, hp=1, inits=(1,), melee=(3, 0, 0, 0, 0, 0), net=_F1),
    TileSpec("bor_brawler", CAT_UNIT, hp=1, inits=(2,), melee=(2, 0, 0, 0, 0, 0)),
    TileSpec("bor_assassin", CAT_UNIT, hp=1, inits=(3,), ranged=_F1, mobility=True),
    TileSpec("bor_medic", CAT_MODULE, hp=1, mod_medic=_F3),
    TileSpec("bor_officer", CAT_MODULE, hp=1, mod_melee=_F3),
    TileSpec("bor_super_officer", CAT_MODULE, hp=2, mod_melee=_F3),
    TileSpec("bor_scout", CAT_MODULE, hp=1, mod_init=_F3),

    # 33..51: MOLOCH (1 HQ + 13 warriors + 5 modules; NH 3.0 PDF p. 16)
    TileSpec("mol_hq", CAT_HQ, hp=20, inits=(0,), melee=_ALL6, mod_ranged=_ALL6),
    TileSpec("mol_blocker", CAT_UNIT, hp=3, inits=(), shield=_F1),
    TileSpec("mol_hybrid", CAT_UNIT, hp=1, inits=(3,), ranged=_F1),
    TileSpec("mol_gauss_cannon", CAT_UNIT, hp=2, inits=(1,), piercing=_F1),
    TileSpec("mol_juggernaut", CAT_UNIT, hp=2, inits=(1,), melee=(2, 0, 0, 0, 0, 0), ranged=(0, 1, 0, 0, 0, 0), shield=_STAR3),
    TileSpec("mol_hunter_killer", CAT_UNIT, hp=1, inits=(3,), melee=_HK4),
    TileSpec("mol_clown", CAT_UNIT, hp=2, inits=(2,), melee=_F2, clown=True),
    TileSpec("mol_armored_hunter", CAT_UNIT, hp=1, inits=(2,), melee=_ALL6, shield=_F2),
    TileSpec("mol_armored_guard", CAT_UNIT, hp=1, inits=(2,), ranged=_SIDE2, shield=_F1),
    TileSpec("mol_guard", CAT_UNIT, hp=1, inits=(2,), ranged=_F2),
    TileSpec("mol_protector", CAT_UNIT, hp=2, inits=(1,), ranged=_F3),
    TileSpec("mol_hornet", CAT_UNIT, hp=1, inits=(1,), melee=(2, 0, 0, 0, 0, 0)),
    TileSpec("mol_net_fighter", CAT_UNIT, hp=1, inits=(), net=_F2),
    TileSpec("mol_stormtrooper", CAT_UNIT, hp=2, inits=(2, 1), ranged=_F1),
    TileSpec("mol_mother", CAT_MODULE, hp=1, mod_extra_act=_F1),
    TileSpec("mol_medic", CAT_MODULE, hp=1, mod_medic=_STAR3),
    TileSpec("mol_brain", CAT_MODULE, hp=1, mod_melee=_STAR3, mod_ranged=_STAR3),
    TileSpec("mol_officer", CAT_MODULE, hp=1, mod_ranged=_STAR3),
    TileSpec("mol_scout", CAT_MODULE, hp=1, mod_init=_STAR3),

    # 52..64: OUTPOST / POSTERUNEK (1 HQ + 6 warriors + 6 modules; NH 3.0 PDF p. 15)
    TileSpec("out_hq", CAT_HQ, hp=20, inits=(0,), melee=_ALL6, mod_extra_act=_ALL6),
    TileSpec("out_runner", CAT_UNIT, hp=1, inits=(2,), melee=_F1, mobility=True),
    TileSpec("out_hmg", CAT_UNIT, hp=1, inits=(2, 1), ranged=_F1),
    TileSpec("out_commando", CAT_UNIT, hp=1, inits=(3,), ranged=_F1),
    TileSpec("out_annihilator", CAT_UNIT, hp=1, inits=(2,), ranged=(2, 0, 0, 0, 0, 0)),
    TileSpec("out_mobile_armor", CAT_UNIT, hp=1, inits=(3, 2), melee=(2, 0, 0, 0, 0, 0), ranged=(0, 0, 0, 0, 0, 1), mobility=True),
    TileSpec("out_brawler", CAT_UNIT, hp=1, inits=(3,), melee=(2, 0, 0, 0, 0, 0)),
    TileSpec("out_saboteur", CAT_MODULE, hp=1, mod_enemy_init=_ALL6),
    TileSpec("out_recon_center", CAT_MODULE, hp=1, recon_center=True),
    TileSpec("out_medic", CAT_MODULE, hp=1, mod_medic=_F3),
    TileSpec("out_officer", CAT_MODULE, hp=1, mod_ranged=_ALL6),
    TileSpec("out_scoper", CAT_MODULE, hp=1, mod_scoper=_ALL6),
    TileSpec("out_scout", CAT_MODULE, hp=1, mod_init=_STAR3),
]

N_TYPES = len(TILE_SPECS)
TILE_NAMES = [s.name for s in TILE_SPECS]
TILE_ID = {n: i for i, n in enumerate(TILE_NAMES)}

T_NONE = TILE_ID["none"]
T_BATTLE = TILE_ID["battle"]
T_MOVE = TILE_ID["move"]
T_SNIPER = TILE_ID["sniper"]
T_PUSH_BACK = TILE_ID["push_back"]
T_GRENADE = TILE_ID["grenade"]
T_BOMB = TILE_ID["bomb"]
T_HEG_HQ = TILE_ID["heg_hq"]
T_BOR_HQ = TILE_ID["bor_hq"]
T_MOL_HQ = TILE_ID["mol_hq"]
T_OUT_HQ = TILE_ID["out_hq"]

# --------------------------------------------------------------------------- #
# Army deck definitions (each army: 1 HQ + 34 draw-pile tiles = 35 total)
# --------------------------------------------------------------------------- #
ARMY_NAMES = ("Hegemony", "Borgo", "Moloch", "Outpost")

ARMY_HQ_SPECS: dict[int, str] = {
    defs.ARMY_HEGEMONY: "heg_hq",
    defs.ARMY_BORGO: "bor_hq",
    defs.ARMY_MOLOCH: "mol_hq",
    defs.ARMY_OUTPOST: "out_hq",
}

ARMY_DECK_SPECS: dict[int, dict[str, int]] = {
    defs.ARMY_HEGEMONY: {
        # Warriors (16)
        "heg_runner": 3,
        "heg_thug": 1,
        "heg_ganger": 4,
        "heg_gladiator": 1,
        "heg_net_fighter": 2,
        "heg_net_master": 1,
        "heg_guard": 1,
        "heg_universal_soldier": 3,
        # Modules (7)
        "heg_the_boss": 1,
        "heg_officer_1": 2,
        "heg_officer_2": 1,
        "heg_scout": 1,
        "heg_transport": 1,
        "heg_quartermaster": 1,
        # Instant Actions (11)
        "battle": 5,
        "move": 3,
        "sniper": 1,
        "push_back": 2,
    },
    defs.ARMY_BORGO: {
        # Warriors (17)
        "bor_mutant": 6,
        "bor_claws": 4,
        "bor_super_mutant": 1,
        "bor_net_fighter": 2,
        "bor_brawler": 2,
        "bor_assassin": 2,
        # Modules (6)
        "bor_medic": 1,
        "bor_officer": 2,
        "bor_super_officer": 1,
        "bor_scout": 2,
        # Instant Actions (11)
        "battle": 6,
        "move": 4,
        "grenade": 1,
    },
    defs.ARMY_MOLOCH: {
        # Warriors (17)
        "mol_blocker": 2,
        "mol_hybrid": 2,
        "mol_gauss_cannon": 1,
        "mol_juggernaut": 1,
        "mol_hunter_killer": 2,
        "mol_clown": 1,
        "mol_armored_hunter": 2,
        "mol_armored_guard": 1,
        "mol_guard": 1,
        "mol_protector": 1,
        "mol_hornet": 1,
        "mol_net_fighter": 1,
        "mol_stormtrooper": 1,
        # Modules (6)
        "mol_mother": 1,
        "mol_medic": 2,
        "mol_brain": 1,
        "mol_officer": 1,
        "mol_scout": 1,
        # Instant Actions (11)
        "bomb": 1,
        "battle": 4,
        "move": 1,
        "push_back": 5,
    },
    defs.ARMY_OUTPOST: {
        # Warriors (12)
        "out_runner": 2,
        "out_hmg": 1,
        "out_commando": 5,
        "out_annihilator": 2,
        "out_mobile_armor": 1,
        "out_brawler": 1,
        # Modules (8)
        "out_saboteur": 1,
        "out_recon_center": 1,
        "out_medic": 2,
        "out_officer": 1,
        "out_scoper": 1,
        "out_scout": 2,
        # Instant Actions (14)
        "battle": 6,
        "move": 7,
        "sniper": 1,
    },
}


def _frozen(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _build_rot_table(getter) -> np.ndarray:
    arr = np.zeros((N_TYPES, defs.N_ROTS, defs.ATTACKS_LEN), dtype=np.int8)
    for t, spec in enumerate(TILE_SPECS):
        base = getter(spec)
        for rot in range(defs.N_ROTS):
            for i, val in enumerate(base):
                arr[t, rot, (rot + i) % defs.N_DIRS] = val
    return _frozen(arr)


# --------------------------------------------------------------------------- #
# Frozen Numba lookup tables
# --------------------------------------------------------------------------- #
HP = _frozen(np.array([s.hp for s in TILE_SPECS], dtype=np.int8))
CATEGORY = _frozen(np.array([s.category for s in TILE_SPECS], dtype=np.int8))
TOKEN_KIND = _frozen(np.array([s.token_kind for s in TILE_SPECS], dtype=np.int8))
IS_MOBILE = _frozen(np.array([1 if s.mobility else 0 for s in TILE_SPECS], dtype=np.int8))
IS_CLOWN = _frozen(np.array([1 if s.clown else 0 for s in TILE_SPECS], dtype=np.int8))
IS_RECON = _frozen(np.array([1 if s.recon_center else 0 for s in TILE_SPECS], dtype=np.int8))

INIT_MASK = _frozen(np.array(
    [sum(1 << lvl for lvl in s.inits) for s in TILE_SPECS], dtype=np.int16
))

ATTACK_ROT = _build_rot_table(lambda s: s.melee)
RANGED_ROT = _build_rot_table(lambda s: s.ranged)
PIERCING_ROT = _build_rot_table(lambda s: s.piercing)
NET_ROT = _build_rot_table(lambda s: s.net)
SHIELD_ROT = _build_rot_table(lambda s: s.shield)
MOD_MELEE_ROT = _build_rot_table(lambda s: s.mod_melee)
MOD_RANGED_ROT = _build_rot_table(lambda s: s.mod_ranged)
MOD_INIT_ROT = _build_rot_table(lambda s: s.mod_init)
MOD_TRANSPORT_ROT = _build_rot_table(lambda s: s.mod_transport)
MOD_MEDIC_ROT = _build_rot_table(lambda s: s.mod_medic)
MOD_QM_ROT = _build_rot_table(lambda s: s.mod_qm)
MOD_EXTRA_ACT_ROT = _build_rot_table(lambda s: s.mod_extra_act)
MOD_ENEMY_INIT_ROT = _build_rot_table(lambda s: s.mod_enemy_init)
MOD_SCOPER_ROT = _build_rot_table(lambda s: s.mod_scoper)

HAS_MELEE = _frozen(ATTACK_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_RANGED = _frozen(RANGED_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_PIERCING = _frozen(PIERCING_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_NET = _frozen(NET_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_SHIELD = _frozen(SHIELD_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_MOD_MELEE = _frozen(MOD_MELEE_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_MOD_RANGED = _frozen(MOD_RANGED_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_MOD_INIT = _frozen(MOD_INIT_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_TRANSPORT = _frozen(MOD_TRANSPORT_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_MEDIC = _frozen(MOD_MEDIC_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_QM = _frozen(MOD_QM_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_EXTRA_ACT = _frozen(MOD_EXTRA_ACT_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_ENEMY_INIT = _frozen(MOD_ENEMY_INIT_ROT[:, 0, :].any(axis=1).astype(np.int8))
HAS_SCOPER = _frozen(MOD_SCOPER_ROT[:, 0, :].any(axis=1).astype(np.int8))

_FLAGS_ARR = np.zeros(N_TYPES, dtype=np.int16)
for _t, _s in enumerate(TILE_SPECS):
    f = NO_FLAG
    if _s.mobility:
        f |= FLAG_MOBILITY
    if HAS_RANGED[_t]:
        f |= FLAG_RANGED
    if HAS_PIERCING[_t]:
        f |= FLAG_PIERCING
    if HAS_NET[_t]:
        f |= FLAG_NET
    if HAS_SHIELD[_t]:
        f |= FLAG_SHIELD
    if _s.category == CAT_MODULE:
        f |= FLAG_MODULE
    if HAS_TRANSPORT[_t]:
        f |= FLAG_TRANSPORT
    if HAS_MEDIC[_t]:
        f |= FLAG_MEDIC
    if HAS_QM[_t]:
        f |= FLAG_QUARTERMASTER
    if _s.clown:
        f |= FLAG_CLOWN
    if HAS_EXTRA_ACT[_t]:
        f |= FLAG_EXTRA_ACT
    if HAS_ENEMY_INIT[_t]:
        f |= FLAG_ENEMY_INIT
    if _s.recon_center:
        f |= FLAG_RECON
    if HAS_SCOPER[_t]:
        f |= FLAG_SCOPER
    _FLAGS_ARR[_t] = f
FLAGS = _frozen(_FLAGS_ARR)

_ALL_DIR_TABLES = (
    ATTACK_ROT, RANGED_ROT, PIERCING_ROT, NET_ROT, SHIELD_ROT,
    MOD_MELEE_ROT, MOD_RANGED_ROT, MOD_INIT_ROT,
    MOD_TRANSPORT_ROT, MOD_MEDIC_ROT, MOD_QM_ROT,
    MOD_EXTRA_ACT_ROT, MOD_ENEMY_INIT_ROT, MOD_SCOPER_ROT,
)

# Smallest p in (1, 2, 3, 6) such that rotating by p leaves ALL directional tables identical
ROT_PERIOD = _frozen(np.array([
    next(
        p for p in (1, 2, 3, 6)
        if all(np.array_equal(tbl[t, p % defs.N_ROTS], tbl[t, 0]) for tbl in _ALL_DIR_TABLES)
    )
    for t in range(N_TYPES)
], dtype=np.int8))

IS_TOKEN = _frozen((CATEGORY == CAT_TOKEN).astype(np.int8))
IS_HQ = _frozen((CATEGORY == CAT_HQ).astype(np.int8))
IS_UNIT = _frozen((CATEGORY == CAT_UNIT).astype(np.int8))
IS_MODULE = _frozen((CATEGORY == CAT_MODULE).astype(np.int8))
IS_PLACEABLE = _frozen(np.isin(CATEGORY, (CAT_HQ, CAT_UNIT, CAT_MODULE)).astype(np.int8))

UNIT_TYPES = _frozen(np.flatnonzero(CATEGORY == CAT_UNIT).astype(np.int8))

# Army tables for Numba:
#   ARMY_HQ[army_id]              -> HQ tile type id
#   ARMY_DECK_COUNTS[army_id, t]  -> copies of tile type t in army's 34-tile deck
_ARMY_HQ = np.zeros(defs.N_ARMIES, dtype=np.int8)
_ARMY_DECK = np.zeros((defs.N_ARMIES, N_TYPES), dtype=np.int8)
for _aid in range(defs.N_ARMIES):
    _ARMY_HQ[_aid] = TILE_ID[ARMY_HQ_SPECS[_aid]]
    for _tname, _cnt in ARMY_DECK_SPECS[_aid].items():
        _ARMY_DECK[_aid, TILE_ID[_tname]] = _cnt

ARMY_HQ = _frozen(_ARMY_HQ)
ARMY_DECK_COUNTS = _frozen(_ARMY_DECK)

# Union of all drawable tile types across all armies (used by DeckSetEncoder)
DRAWABLE_ANY = _frozen((ARMY_DECK_COUNTS.sum(axis=0) > 0).astype(np.int8))
DECK_COUNT = _frozen(ARMY_DECK_COUNTS.max(axis=0).astype(np.int8))  # compatibility helper

# --------------------------------------------------------------------------- #
# Invariants
# --------------------------------------------------------------------------- #
assert N_TYPES == defs.N_TILE_TYPES, (N_TYPES, defs.N_TILE_TYPES)
assert len(set(TILE_NAMES)) == N_TYPES, "duplicate tile names"
assert TILE_NAMES[0] == "none" and T_NONE == defs.T_NONE == 0
assert CATEGORY[0] == CAT_NONE and HP[0] == 0 and INIT_MASK[0] == 0
assert (CATEGORY[1:] != CAT_NONE).all()

for _aid in range(defs.N_ARMIES):
    assert CATEGORY[ARMY_HQ[_aid]] == CAT_HQ
    assert ROT_PERIOD[ARMY_HQ[_aid]] == 1
    assert ARMY_DECK_COUNTS[_aid, ARMY_HQ[_aid]] == 0
    assert int(ARMY_DECK_COUNTS[_aid].sum()) == defs.DECK_LEN, (
        ARMY_NAMES[_aid], int(ARMY_DECK_COUNTS[_aid].sum()), defs.DECK_LEN
    )

for _t, _s in enumerate(TILE_SPECS):
    for _vec in (
        _s.melee, _s.ranged, _s.piercing, _s.net, _s.shield,
        _s.mod_melee, _s.mod_ranged, _s.mod_init,
        _s.mod_transport, _s.mod_medic, _s.mod_qm,
        _s.mod_extra_act, _s.mod_enemy_init, _s.mod_scoper,
    ):
        assert len(_vec) == defs.ATTACKS_LEN, _s.name
    assert all(0 <= lvl <= defs.MAX_INITIATIVE for lvl in _s.inits), _s.name
    if CATEGORY[_t] in (CAT_HQ, CAT_UNIT, CAT_MODULE):
        assert HP[_t] > 0, _s.name
    if CATEGORY[_t] == CAT_TOKEN:
        assert HP[_t] == 0 and INIT_MASK[_t] == 0 and TOKEN_KIND[_t] != defs.ATOK_NONE, _s.name

assert all(ROT_PERIOD[t] in (1, 2, 3, 6) for t in range(N_TYPES))


# --------------------------------------------------------------------------- #
# Automatic Numba disk-cache invalidation when tile tables change!
# Numba `@njit(cache=True)` serializes read-only global NumPy arrays directly
# into `.nbc` files and does NOT detect edits in imported `tiles.py`.
# Running this check on import (before battle/rules/encode load) guarantees
# stale `.nbc`/`.nbi` caches can NEVER silently run outdated tile tables.
# --------------------------------------------------------------------------- #
def _compute_numba_tables_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(f"layout={defs.LAYOUT_VERSION};types={N_TYPES};".encode("utf-8"))
    for arr in (
        HP, CATEGORY, TOKEN_KIND, IS_MOBILE, IS_CLOWN, IS_RECON, INIT_MASK,
        ROT_PERIOD, ARMY_HQ, ARMY_DECK_COUNTS, *_ALL_DIR_TABLES,
    ):
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _ensure_fresh_numba_cache() -> None:
    pkg_root = Path(__file__).resolve().parent
    stamp_dir = pkg_root / "__pycache__"
    stamp_file = stamp_dir / ".numba_tiles_stamp"
    cur_fp = _compute_numba_tables_fingerprint()
    try:
        if stamp_file.exists() and stamp_file.read_text(encoding="utf-8").strip() == cur_fp:
            return
    except OSError:
        pass
    # Tile tables changed -> purge all `.nbc`/`.nbi` caches under `src/nhex`!
    for pattern in ("*.nbc", "*.nbi"):
        for cache_file in pkg_root.rglob(pattern):
            try:
                cache_file.unlink(missing_ok=True)
            except OSError:
                pass
    try:
        stamp_dir.mkdir(parents=True, exist_ok=True)
        stamp_file.write_text(cur_fp, encoding="utf-8")
    except OSError:
        pass


_ensure_fresh_numba_cache()
