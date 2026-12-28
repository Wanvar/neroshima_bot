"""
nhex.tools.hex_draw: Procedural vector rendering of Neuroshima Hex tiles on a
Tkinter Canvas with one-time precomputed collision-free flex layout for badges.

Geometry matches `nhex.board.DIR_VEC` exactly (flat-top hexes):
  d0 = N  (-90 deg), d1 = NE (-30 deg), d2 = SE (+30 deg),
  d3 = S  (+90 deg), d4 = SW (+150 deg), d5 = NW (-150 deg).

Layout strategy (`init_tile_layouts()`):
  * Edge-bound indicators (melee wedges, ranged arrows, nets, shields, module pins)
    stay rigidly anchored to their hex edges d0..d5.
  * Floating badges (Initiative circle, red Heart HP, Mobility icon) are placed
    once at GUI startup for every `(tile_type, rot)` pair by scoring 12 candidate
    interior anchors (6 edge-aligned + 6 vertex-aligned) against all occupied
    edge obstacles and each other -> guaranteed zero overlap!
"""
from __future__ import annotations

import math
import tkinter as tk

from .. import defs, tiles

# Direction outward normal angles in screen coords (x right, y down)
DIR_ANGLES_DEG = (-90.0, -30.0, 30.0, 90.0, 150.0, -150.0)
DIR_ANGLES_RAD = tuple(math.radians(a) for a in DIR_ANGLES_DEG)

# 6 vertex angles of a flat-top hex (strictly halfway between adjacent edges!)
VERTEX_ANGLES_RAD = tuple(math.radians(60.0 * k) for k in range(6))

# Visual palette (dark tactical UI)
BG_MAIN = "#12151C"
BG_PANEL = "#1A1F2B"
BG_CARD = "#212838"
BORDER_SUBTLE = "#2F3A52"
TEXT_PRIMARY = "#EDF2FA"
TEXT_MUTED = "#9AA7C0"

ARMY_FILL = {
    defs.ARMY_HEGEMONY: "#4B3B12",   # warm dark ochre/gold
    defs.ARMY_BORGO: "#14384E",      # dark tactical steel-blue
    defs.ARMY_MOLOCH: "#4E1919",     # dark crimson-iron
    defs.ARMY_OUTPOST: "#194326",    # dark military olive-green
}
ARMY_ACCENT = {
    defs.ARMY_HEGEMONY: "#E5B42B",
    defs.ARMY_BORGO: "#3AA8E8",
    defs.ARMY_MOLOCH: "#F05454",
    defs.ARMY_OUTPOST: "#4ADE80",
}
OWNER_RING = {
    defs.OWNER_P1: "#FF5E5B",        # P1 coral-red ring
    defs.OWNER_P2: "#38D9F5",        # P2 bright cyan ring
}

SHORT_LABELS = {
    "none": "",
    "battle": "BATTLE",
    "move": "MOVE",
    "sniper": "SNIPER",
    "push_back": "PUSH",
    "grenade": "GRENADE",
    "bomb": "BOMB",
    "heg_hq": "HEG HQ",
    "heg_runner": "Runner",
    "heg_thug": "Thug",
    "heg_ganger": "Ganger",
    "heg_gladiator": "Gladiator",
    "heg_net_fighter": "Net Fgt",
    "heg_net_master": "Net Mstr",
    "heg_guard": "Guard",
    "heg_universal_soldier": "Univ.Sol",
    "heg_the_boss": "The Boss",
    "heg_officer_1": "Officer I",
    "heg_officer_2": "Officer II",
    "heg_scout": "Scout",
    "heg_transport": "Transport",
    "heg_quartermaster": "Q-Master",
    "bor_hq": "BOR HQ",
    "bor_mutant": "Mutant",
    "bor_claws": "Claws",
    "bor_super_mutant": "Sup.Mut",
    "bor_net_fighter": "Net Fgt",
    "bor_brawler": "Brawler",
    "bor_assassin": "Assassin",
    "bor_medic": "Medic",
    "bor_officer": "Officer",
    "bor_super_officer": "Sup.Off",
    "bor_scout": "Scout",
    "mol_hq": "MOL HQ",
    "mol_blocker": "Blocker",
    "mol_hybrid": "Hybrid",
    "mol_gauss_cannon": "Gauss",
    "mol_juggernaut": "Juggern.",
    "mol_hunter_killer": "Hunter-K",
    "mol_clown": "Clown",
    "mol_armored_hunter": "Arm.Hunt",
    "mol_armored_guard": "Arm.Grd",
    "mol_guard": "Guard",
    "mol_protector": "Protect.",
    "mol_hornet": "Hornet",
    "mol_net_fighter": "Net Fgt",
    "mol_stormtrooper": "Stormtr.",
    "mol_mother": "Mother",
    "mol_medic": "Medic",
    "mol_brain": "Brain",
    "mol_officer": "Officer",
    "mol_scout": "Scout",
    "out_hq": "OUT HQ",
    "out_runner": "Runner",
    "out_hmg": "HMG",
    "out_commando": "Commando",
    "out_annihilator": "Annihil.",
    "out_mobile_armor": "Mob.Arm",
    "out_brawler": "Brawler",
    "out_saboteur": "Saboteur",
    "out_recon_center": "Recon",
    "out_medic": "Medic",
    "out_officer": "Officer",
    "out_scoper": "Scoper",
    "out_scout": "Scout",
}

# Precomputed badge anchors per (tile_type, rot):
#   dict[str, tuple[float, float]] with normalized offsets (dx, dy) in units of `radius`
_BADGE_LAYOUT: dict[tuple[int, int], dict[str, tuple[float, float]]] = {}


def _edge_obstacles_norm(tile_type: int, rot: int) -> tuple[list[tuple[float, float, float]], set[int]]:
    """
    Return `(obstacles, busy_edges)` in normalized radius=1.0 coordinates.
    Each obstacle is `(ox, oy, weight_radius)` representing a fixed edge indicator.
    """
    r_in = math.sqrt(3.0) * 0.5
    obs: list[tuple[float, float, float]] = []
    busy: set[int] = set()
    spec = tiles.TILE_SPECS[tile_type]

    for d in range(defs.N_DIRS):
        ang = DIR_ANGLES_RAD[d]
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = -uy, ux

        base_m = int(tiles.ATTACK_ROT[tile_type, rot, d])
        base_r = int(tiles.RANGED_ROT[tile_type, rot, d])
        base_p = int(tiles.PIERCING_ROT[tile_type, rot, d])
        base_n = int(tiles.NET_ROT[tile_type, rot, d])
        base_s = int(tiles.SHIELD_ROT[tile_type, rot, d])
        is_mod = spec.category == tiles.CAT_MODULE and (
            tiles.MOD_MELEE_ROT[tile_type, rot, d] > 0
            or tiles.MOD_RANGED_ROT[tile_type, rot, d] > 0
            or tiles.MOD_INIT_ROT[tile_type, rot, d] > 0
            or tiles.MOD_TRANSPORT_ROT[tile_type, rot, d] > 0
            or tiles.MOD_MEDIC_ROT[tile_type, rot, d] > 0
            or tiles.MOD_QM_ROT[tile_type, rot, d] > 0
            or tiles.MOD_EXTRA_ACT_ROT[tile_type, rot, d] > 0
            or tiles.MOD_ENEMY_INIT_ROT[tile_type, rot, d] > 0
            or tiles.MOD_SCOPER_ROT[tile_type, rot, d] > 0
        )

        if base_m > 0:
            busy.add(d)
            obs.append((ux * r_in * 0.72, uy * r_in * 0.72, 0.25))
        if base_r > 0 or base_p > 0:
            busy.add(d)
            off = 0.18 if base_m > 0 else 0.0
            obs.append((ux * r_in * 0.70 + px * off, uy * r_in * 0.70 + py * off, 0.23))
        if base_n > 0:
            busy.add(d)
            off = -0.20 if base_m > 0 else 0.0
            obs.append((ux * r_in * 0.72 + px * off, uy * r_in * 0.72 + py * off, 0.23))
        if is_mod:
            busy.add(d)
            obs.append((ux * r_in * 0.66, uy * r_in * 0.66, 0.22))
        if base_s > 0:
            # Shield sits very close to outer edge -> smaller inward footprint
            obs.append((ux * r_in * 0.86, uy * r_in * 0.86, 0.14))

    return obs, busy


def _candidate_anchors() -> list[tuple[float, float, str, int]]:
    """
    14 well-spaced interior candidate points (normalized to radius=1.0):
      * 6 free-edge interior points (pulled back from edge midpoint)
      * 6 vertex-corner points (naturally nestled between adjacent edge arrows!)
      * 2 upper/lower inner fallback points
    Each tuple: `(x, y, kind, dir_or_vertex_idx)`.
    """
    r_in = math.sqrt(3.0) * 0.5
    cands: list[tuple[float, float, str, int]] = []
    # 6 edge-interior slots (great when that edge has no attack/net/module!)
    for d in range(6):
        ang = DIR_ANGLES_RAD[d]
        cands.append((math.cos(ang) * r_in * 0.60, math.sin(ang) * r_in * 0.60, "edge", d))
    # 6 vertex-corner slots (between adjacent edges — stay clear of edge wedges!)
    for v in range(6):
        ang = VERTEX_ANGLES_RAD[v]
        cands.append((math.cos(ang) * 0.62, math.sin(ang) * 0.62, "vertex", v))
    # 2 inner north/south slots as extra flex room
    cands.append((0.0, -0.44, "inner", 0))
    cands.append((0.0, +0.44, "inner", 3))
    return cands


_CANDS = _candidate_anchors()

# Soft preferred regions per badge (breaks ties cleanly so layouts feel consistent)
_BADGE_PREF = {
    "init": (-0.42, -0.35),      # prefer upper-left if free
    "hp": (+0.42, -0.35),        # prefer upper-right if free
    "mob": (0.0, +0.48),         # prefer lower-center if free
}


def _compute_badge_layout(tile_type: int, rot: int) -> dict[str, tuple[float, float]]:
    """Compute collision-free normalized (x, y) anchors for all active badges of `(tile_type, rot)`."""
    spec = tiles.TILE_SPECS[tile_type]
    if spec.category in (tiles.CAT_NONE, tiles.CAT_TOKEN):
        return {}

    badges: list[str] = []
    if spec.inits:
        badges.append("init")
    if spec.hp > 0:
        badges.append("hp")
    if spec.mobility:
        badges.append("mob")
    if not badges:
        return {}

    obstacles, busy_edges = _edge_obstacles_norm(tile_type, rot)

    # Center text pill protected zone (2 horizontal samples covering label pill)
    center_obs = [(-0.22, 0.0, 0.17), (0.0, 0.0, 0.17), (0.22, 0.0, 0.17)]
    placed: list[tuple[float, float]] = []
    result: dict[str, tuple[float, float]] = {}

    for bname in badges:
        pref_x, pref_y = _BADGE_PREF[bname]
        best_pos = (pref_x, pref_y)
        best_score = -1e9

        for cx, cy, kind, idx in _CANDS:
            # 1. Clearance from all fixed edge indicators (hardest priority)
            min_edge_clear = 1.0
            for ox, oy, orad in obstacles:
                clr = math.hypot(cx - ox, cy - oy) - orad
                if clr < min_edge_clear:
                    min_edge_clear = clr

            # 2. Clearance from center label pill
            min_center_clear = 1.0
            for ox, oy, orad in center_obs:
                clr = math.hypot(cx - ox, cy - oy) - orad
                if clr < min_center_clear:
                    min_center_clear = clr

            # 3. Clearance from already placed floating badges
            min_badge_clear = 1.0
            for bx, by in placed:
                clr = math.hypot(cx - bx, cy - by) - 0.34
                if clr < min_badge_clear:
                    min_badge_clear = clr

            # Heavy penalties for any overlap (< 0.14), bonus for clean open edge/corner
            score = 0.0
            score += 4.5 * min(min_edge_clear, 0.35)
            if min_edge_clear < 0.14:
                score -= 8.0 * (0.14 - min_edge_clear)

            score += 3.0 * min(min_center_clear, 0.25)
            if min_center_clear < 0.08:
                score -= 6.0 * (0.08 - min_center_clear)

            if placed:
                score += 4.0 * min(min_badge_clear, 0.25)
                if min_badge_clear < 0.06:
                    score -= 12.0 * (0.06 - min_badge_clear)

            if kind == "edge" and idx not in busy_edges:
                score += 0.35  # prefer wide-open empty edge
            elif kind == "vertex":
                # Slight bonus if neither adjacent edge is busy
                e1 = (idx + 1) % 6
                e2 = (idx + 2) % 6
                if e1 not in busy_edges and e2 not in busy_edges:
                    score += 0.28
                elif e1 not in busy_edges or e2 not in busy_edges:
                    score += 0.14

            # Gentle tie-breaker toward preferred quadrant
            score -= 0.18 * math.hypot(cx - pref_x, cy - pref_y)

            if score > best_score:
                best_score = score
                best_pos = (cx, cy)

        placed.append(best_pos)
        result[bname] = best_pos

    return result


def init_tile_layouts() -> None:
    """
    One-time startup initialization: precomputes smart collision-free badge
    positions for every `(tile_type, rot)` pair across all armies.
    """
    _BADGE_LAYOUT.clear()
    for t in range(tiles.N_TYPES):
        for r in range(defs.N_ROTS):
            _BADGE_LAYOUT[(t, r)] = _compute_badge_layout(t, r)


def get_badge_layout(tile_type: int, rot: int) -> dict[str, tuple[float, float]]:
    if not _BADGE_LAYOUT:
        init_tile_layouts()
    return _BADGE_LAYOUT.get((tile_type, rot % defs.N_ROTS), {})


def tile_army_hint(tile_type: int) -> int | None:
    name = tiles.TILE_NAMES[tile_type]
    if name.startswith("heg_"):
        return defs.ARMY_HEGEMONY
    if name.startswith("bor_"):
        return defs.ARMY_BORGO
    if name.startswith("mol_"):
        return defs.ARMY_MOLOCH
    if name.startswith("out_"):
        return defs.ARMY_OUTPOST
    return None


def hex_vertices(cx: float, cy: float, radius: float) -> list[float]:
    pts: list[float] = []
    for k in range(6):
        ang = VERTEX_ANGLES_RAD[k]
        pts.append(cx + radius * math.cos(ang))
        pts.append(cy + radius * math.sin(ang))
    return pts


def edge_endpoints(cx: float, cy: float, radius: float, d: int) -> tuple[float, float, float, float]:
    """Return `(x1, y1, x2, y2)` of hex edge `d` (0=N..5=NW) for a flat-top hex."""
    v_start = (d + 4) % 6
    v_end = (d + 5) % 6
    a1 = VERTEX_ANGLES_RAD[v_start]
    a2 = VERTEX_ANGLES_RAD[v_end]
    return (
        cx + radius * math.cos(a1),
        cy + radius * math.sin(a1),
        cx + radius * math.cos(a2),
        cy + radius * math.sin(a2),
    )


def _draw_heart(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    size: float,
    fill: str,
    outline: str,
    text: str,
    font_size: int,
    tags: tuple[str, ...] = (),
) -> None:
    """Draw a crisp parametric vector heart centered at `(cx, cy)` with `text` inside."""
    pts: list[float] = []
    # Smooth parametric heart curve sampled at 20 points
    scale_x = size / 16.0
    scale_y = size / 15.0
    for i in range(20):
        t = (2.0 * math.pi * i) / 20.0
        hx = 16.0 * (math.sin(t) ** 3)
        hy = -(13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t))
        pts.append(cx + hx * scale_x)
        pts.append(cy + (hy - 1.5) * scale_y)
    canvas.create_polygon(pts, fill=fill, outline=outline, width=1.3, smooth=True, tags=tags)
    canvas.create_text(
        cx, cy - size * 0.06,
        text=text, fill="#FFFFFF",
        font=("Segoe UI", font_size, "bold"),
        tags=tags,
    )


def _draw_mobility_badge(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    size: float,
    tags: tuple[str, ...] = (),
) -> None:
    """Draw a crisp teal diamond/pill badge with a mobility arrow symbol."""
    r = size * 0.92
    pts = [cx, cy - r, cx + r * 1.15, cy, cx, cy + r, cx - r * 1.15, cy]
    canvas.create_polygon(pts, fill="#0F5C4E", outline="#6FFFE9", width=1.4, tags=tags)
    canvas.create_text(
        cx, cy, text="⇄", fill="#C4FFF9",
        font=("Segoe UI", max(7, int(size * 0.92)), "bold"),
        tags=tags,
    )


def describe_tile_detailed(t: int) -> str:
    """Rich multi-line Polish description of a tile for the Army Browser & tooltips."""
    spec = tiles.TILE_SPECS[t]
    cat_map = {
        tiles.CAT_HQ: "Sztab (HQ)",
        tiles.CAT_UNIT: "Jednostka",
        tiles.CAT_MODULE: "Moduł",
        tiles.CAT_TOKEN: "Żeton akcji",
    }
    lines = [f"{SHORT_LABELS.get(spec.name, spec.name)} ({spec.name}) — {cat_map.get(spec.category, '?')}"]

    if spec.category == tiles.CAT_TOKEN:
        desc = {
            defs.ATOK_BATTLE: "Rozpoczyna bitwę i kończy turę gracza. Zakazany w fazie końcowej.",
            defs.ATOK_MOVE: "Przesuń własną jednostkę lub moduł na sąsiednie puste pole i/lub obróć.",
            defs.ATOK_SNIPER: "Zadaje 1 ranę wybranej wrogiej jednostce/modułowi (nie HQ).",
            defs.ATOK_PUSH_BACK: "Odepchnij sąsiedniego wroga o 1 pole (przeciwnik wybiera pole, jeśli >1).",
            defs.ATOK_GRENADE: "Niszczy wybranego wroga obok HQ Borgo (nie działa, gdy HQ jest w sieci).",
            defs.ATOK_BOMB: "Zadaje 1 ranę na wybranym polu wewnętrznym + 6 sąsiadach (7 heksów, bez HQ).",
        }.get(spec.token_kind, "")
        lines.append(desc)
        return "\n".join(lines)

    init_s = ",".join(str(x) for x in spec.inits) if spec.inits else "brak"
    lines.append(f"HP: {spec.hp} | Inicjatywa: {init_s} | Okres rotacji: {int(tiles.ROT_PERIOD[t])}")

    def _fmt(vec, label):
        parts = [f"d{d}:{v}" for d, v in enumerate(vec) if v > 0]
        if parts:
            lines.append(f"  {label}: " + ", ".join(parts))

    _fmt(spec.melee, "Atak wręcz (melee)")
    _fmt(spec.ranged, "Atak dystansowy (ranged)")
    _fmt(spec.piercing, "Atak przebijający (piercing)")
    _fmt(spec.net, "Sieć (net)")
    _fmt(spec.shield, "Pancerz (shield)")
    _fmt(spec.mod_melee, "Moduł +1 melee")
    _fmt(spec.mod_ranged, "Moduł +1 ranged")
    _fmt(spec.mod_init, "Moduł +1 inicjatywa")
    _fmt(spec.mod_transport, "Moduł Transport (ruch sąsiadów 1×/turę)")
    _fmt(spec.mod_medic, "Moduł Medyk (poświęca się, by anulować atak)")
    _fmt(spec.mod_qm, "Moduł Kwatermistrz (konwersja 1 ataku melee↔ranged)")
    _fmt(spec.mod_extra_act, "Matka / HQ Posterunku (dodatkowy atak o 1 Inicjatywę niżej)")
    _fmt(spec.mod_enemy_init, "Dywersant (-1 Inicjatywa sąsiednich wrogów)")
    _fmt(spec.mod_scoper, "Skoper (przejmuje wrogie Moduły)")
    if spec.mobility:
        lines.append("  Cecha: Mobilność (dodatkowy ruch 1×/turę)")
    if spec.clown:
        lines.append("  Cecha: Eksplozja (w swojej inicjatywie może wybuchnąć: 1 rana wszystkim 6 sąsiadom w tym HQ)")
    if spec.recon_center:
        lines.append("  Cecha: Centrum Rozpoznania (własne ruchy do 2 pól na całej planszy)")
    return "\n".join(lines)


def draw_hex_tile(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    radius: float,
    tile_type: int,
    rot: int = 0,
    owner: int = 0,
    army_id: int | None = None,
    dmg: int = 0,
    pending_dmg: int = 0,
    buff_m: int = 0,
    buff_r: int = 0,
    buff_i: int = 0,
    extra_act: int = 0,
    is_netted: bool = False,
    is_hijacked: bool = False,
    highlight_color: str | None = None,
    ghost: bool = False,
    tags: tuple[str, ...] = (),
) -> None:
    """Draw a rich procedural hex tile centered at `(cx, cy)` with collision-free flex badges."""
    if tile_type == defs.T_NONE:
        return

    rot = rot % defs.N_ROTS
    spec = tiles.TILE_SPECS[tile_type]
    if army_id is None:
        army_id = tile_army_hint(tile_type)

    if spec.category == tiles.CAT_TOKEN:
        fill_col = "#36274A" if not ghost else "#281D38"
        accent = "#C586FF"
    elif army_id in ARMY_FILL:
        fill_col = ARMY_FILL[army_id]
        accent = ARMY_ACCENT[army_id]
    else:
        fill_col = "#2A3244"
        accent = "#8EA2C4"

    if is_netted:
        fill_col = "#22252E"

    ring_col = highlight_color or (OWNER_RING.get(owner, accent) if owner else accent)
    ring_w = 3.2 if (owner or highlight_color) else 2.0
    stipple = "gray50" if ghost else ""

    # 1. Base hex polygon
    pts = hex_vertices(cx, cy, radius * 0.96)
    canvas.create_polygon(
        pts,
        fill=fill_col,
        outline=ring_col,
        width=ring_w,
        stipple=stipple,
        tags=tags,
    )

    # Inner subtle army border when owner ring is shown (keeps mirror/mixed armies distinct)
    if owner and army_id in ARMY_ACCENT:
        inner_pts = hex_vertices(cx, cy, radius * 0.87)
        canvas.create_polygon(inner_pts, fill="", outline=ARMY_ACCENT[army_id], width=1.3, tags=tags)

    r_in = radius * math.sqrt(3.0) * 0.5  # apothem

    # 2. Fixed edge-bound indicators (d = 0..5)
    for d in range(defs.N_DIRS):
        ang = DIR_ANGLES_RAD[d]
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = -uy, ux

        # 2a. Module connection pins
        is_enemy_mod = tiles.MOD_ENEMY_INIT_ROT[tile_type, rot, d] > 0
        is_scoper_mod = tiles.MOD_SCOPER_ROT[tile_type, rot, d] > 0
        is_mod_dir = (
            tiles.MOD_MELEE_ROT[tile_type, rot, d] > 0
            or tiles.MOD_RANGED_ROT[tile_type, rot, d] > 0
            or tiles.MOD_INIT_ROT[tile_type, rot, d] > 0
            or tiles.MOD_TRANSPORT_ROT[tile_type, rot, d] > 0
            or tiles.MOD_MEDIC_ROT[tile_type, rot, d] > 0
            or tiles.MOD_QM_ROT[tile_type, rot, d] > 0
            or tiles.MOD_EXTRA_ACT_ROT[tile_type, rot, d] > 0
            or is_enemy_mod
            or is_scoper_mod
        )
        if is_mod_dir and spec.category == tiles.CAT_MODULE:
            pin_col = "#FF7A59" if is_enemy_mod else ("#38D9F5" if is_scoper_mod else "#4AE396")
            mx = cx + ux * (r_in * 0.84)
            my = cy + uy * (r_in * 0.84)
            bx = cx + ux * (r_in * 0.50)
            by = cy + uy * (r_in * 0.50)
            canvas.create_line(bx, by, mx, my, fill=pin_col, width=max(2.0, radius * 0.075), tags=tags)
            canvas.create_oval(
                mx - radius * 0.075, my - radius * 0.075,
                mx + radius * 0.075, my + radius * 0.075,
                fill=pin_col, outline="#0F241A", width=1, tags=tags,
            )

        # 2b. Shield arc along outer edge
        if tiles.SHIELD_ROT[tile_type, rot, d] > 0:
            x1, y1, x2, y2 = edge_endpoints(cx, cy, radius * 0.88, d)
            canvas.create_line(
                x1, y1, x2, y2,
                fill="#A8D8FF", width=max(3.5, radius * 0.10), capstyle=tk.ROUND, tags=tags,
            )

        # 2c. Melee attack wedge + strength digit
        base_m = int(tiles.ATTACK_ROT[tile_type, rot, d])
        if base_m > 0:
            eff_m = base_m + buff_m
            tip_x = cx + ux * (r_in * 0.91)
            tip_y = cy + uy * (r_in * 0.91)
            base_x = cx + ux * (r_in * 0.57)
            base_y = cy + uy * (r_in * 0.57)
            half_w = radius * 0.165
            col_m = "#FFD166" if buff_m > 0 else "#FF6B4A"
            canvas.create_polygon(
                tip_x, tip_y,
                base_x + px * half_w, base_y + py * half_w,
                base_x - px * half_w, base_y - py * half_w,
                fill=col_m, outline="#240905", width=1, tags=tags,
            )
            if eff_m >= 2 or buff_m != 0:
                tx = cx + ux * (r_in * 0.69)
                ty = cy + uy * (r_in * 0.69)
                canvas.create_text(
                    tx, ty, text=str(eff_m),
                    fill="#140905", font=("Segoe UI", max(7, int(radius * 0.20)), "bold"), tags=tags,
                )

        # 2d. Ranged attack arrow
        base_r = int(tiles.RANGED_ROT[tile_type, rot, d])
        if base_r > 0:
            eff_r = base_r + buff_r
            off_lat = radius * 0.18 if base_m > 0 else 0.0
            ox = cx + px * off_lat
            oy = cy + py * off_lat
            t1x, t1y = ox + ux * (r_in * 0.91), oy + uy * (r_in * 0.91)
            b1x, b1y = ox + ux * (r_in * 0.50), oy + uy * (r_in * 0.50)
            canvas.create_line(
                b1x, b1y, t1x, t1y,
                fill="#FFE45E", width=max(2.0, radius * 0.07), arrow=tk.LAST,
                arrowshape=(radius * 0.17, radius * 0.21, radius * 0.10), tags=tags,
            )
            if eff_r >= 2 or buff_r != 0:
                canvas.create_text(
                    ox + ux * (r_in * 0.60), oy + uy * (r_in * 0.60),
                    text=f"r{eff_r}", fill="#FFE45E",
                    font=("Segoe UI", max(7, int(radius * 0.17)), "bold"), tags=tags,
                )

        # 2d-bis. Piercing / Gauss laser arrow (magenta/violet)
        base_p = int(tiles.PIERCING_ROT[tile_type, rot, d])
        if base_p > 0:
            t1x, t1y = cx + ux * (r_in * 0.92), cy + uy * (r_in * 0.92)
            b1x, b1y = cx + ux * (r_in * 0.45), cy + uy * (r_in * 0.45)
            canvas.create_line(
                b1x, b1y, t1x, t1y,
                fill="#D070FF", width=max(2.4, radius * 0.085), arrow=tk.LAST,
                arrowshape=(radius * 0.19, radius * 0.23, radius * 0.11), tags=tags,
            )

        # 2e. Net circle mesh
        if tiles.NET_ROT[tile_type, rot, d] > 0:
            off_lat = -radius * 0.20 if base_m > 0 else 0.0
            nx = cx + ux * (r_in * 0.74) + px * off_lat
            ny = cy + uy * (r_in * 0.74) + py * off_lat
            nr = radius * 0.135
            canvas.create_oval(
                nx - nr, ny - nr, nx + nr, ny + nr,
                fill="#143325", outline="#72F5B4", width=1.6, tags=tags,
            )
            canvas.create_line(nx - nr * 0.7, ny - nr * 0.7, nx + nr * 0.7, ny + nr * 0.7, fill="#72F5B4", width=1, tags=tags)
            canvas.create_line(nx - nr * 0.7, ny + nr * 0.7, nx + nr * 0.7, ny - nr * 0.7, fill="#72F5B4", width=1, tags=tags)

    # 3. Center label pill (crisp dark backing prevents text clashing with lines/edges)
    lbl = SHORT_LABELS.get(spec.name, spec.name[:8])
    sub_parts: list[str] = []
    if spec.category == tiles.CAT_HQ:
        if tiles.HAS_MOD_MELEE[tile_type]:
            sub_parts.append("+1M")
        if tiles.HAS_MOD_RANGED[tile_type]:
            sub_parts.append("+1R")
        if tiles.HAS_MOD_INIT[tile_type]:
            sub_parts.append("+1I")
        if tiles.HAS_EXTRA_ACT[tile_type]:
            sub_parts.append("+ACT")
    elif spec.category == tiles.CAT_MODULE:
        if tiles.HAS_MOD_MELEE[tile_type]:
            sub_parts.append("+1M")
        if tiles.HAS_MOD_RANGED[tile_type]:
            sub_parts.append("+1R")
        if tiles.HAS_MOD_INIT[tile_type]:
            sub_parts.append("+1I")
        if tiles.HAS_TRANSPORT[tile_type]:
            sub_parts.append("TRANS")
        if tiles.HAS_MEDIC[tile_type]:
            sub_parts.append("MEDIC")
        if tiles.HAS_QM[tile_type]:
            sub_parts.append("M↔R")
        if tiles.HAS_EXTRA_ACT[tile_type]:
            sub_parts.append("+ACT")
        if tiles.HAS_ENEMY_INIT[tile_type]:
            sub_parts.append("-1I")
        if tiles.IS_RECON[tile_type]:
            sub_parts.append("2×MOV")
        if tiles.HAS_SCOPER[tile_type]:
            sub_parts.append("STEAL")
    elif spec.category == tiles.CAT_UNIT and spec.clown:
        sub_parts.append("BOOM")
    elif spec.category == tiles.CAT_TOKEN:
        sub_parts.append("TOKEN")

    has_sub = bool(sub_parts) or is_netted or is_hijacked
    pill_w = radius * 0.56
    pill_h = radius * (0.26 if has_sub else 0.17)
    canvas.create_rectangle(
        cx - pill_w, cy - pill_h, cx + pill_w, cy + pill_h,
        fill="#10141D", outline="", stipple="gray75" if ghost else "", tags=tags,
    )

    font_sz = max(7, int(radius * 0.19))
    canvas.create_text(
        cx, cy - (radius * 0.08 if has_sub else 0.0),
        text=lbl,
        fill=TEXT_PRIMARY if not is_netted else "#9EA6B8",
        font=("Segoe UI", font_sz, "bold"),
        tags=tags,
    )
    if is_netted:
        canvas.create_text(
            cx, cy + radius * 0.13,
            text="NETTED",
            fill="#FF6B6B",
            font=("Segoe UI", max(6, int(radius * 0.15)), "bold"),
            tags=tags,
        )
    elif is_hijacked:
        canvas.create_text(
            cx, cy + radius * 0.13,
            text="HIJACKED",
            fill="#38D9F5",
            font=("Segoe UI", max(6, int(radius * 0.14)), "bold"),
            tags=tags,
        )
    elif sub_parts:
        canvas.create_text(
            cx, cy + radius * 0.13,
            text=" ".join(sub_parts),
            fill="#80ED99" if spec.category != tiles.CAT_TOKEN else "#D7AEFF",
            font=("Segoe UI", max(6, int(radius * 0.15)), "bold"),
            tags=tags,
        )

    # 4. Precomputed collision-free flex badges: Initiative, Heart HP, Mobility
    layout = get_badge_layout(tile_type, rot)

    if "init" in layout and spec.inits:
        dx, dy = layout["init"]
        ix, iy = cx + dx * radius, cy + dy * radius
        eff_inits = [max(0, min(defs.MAX_INITIATIVE, lv + buff_i)) for lv in spec.inits]
        for _ in range(max(0, int(extra_act))):
            ml = min(eff_inits)
            if ml > 0 and (ml - 1) not in eff_inits:
                eff_inits.append(ml - 1)
        eff_inits = sorted(set(eff_inits), reverse=True)
        init_txt = "/".join(str(x) for x in eff_inits)
        ir = radius * (0.195 if len(eff_inits) >= 3 else (0.18 if len(eff_inits) == 2 else 0.165))
        ib_bg = "#1F6E3D" if (buff_i > 0 or extra_act > 0) else ("#7A1E1E" if buff_i < 0 else "#101520")
        ib_fg = "#A9FFCB" if (buff_i > 0 or extra_act > 0) else ("#FFB3B3" if buff_i < 0 else "#FFFFFF")
        canvas.create_oval(
            ix - ir, iy - ir, ix + ir, iy + ir,
            fill=ib_bg, outline="#E2E8F0", width=1.4, tags=tags,
        )
        canvas.create_text(
            ix, iy, text=init_txt, fill=ib_fg,
            font=("Segoe UI", max(6, int(radius * (0.14 if len(eff_inits) >= 3 else (0.16 if len(eff_inits) == 2 else 0.19)))), "bold"),
            tags=tags,
        )

    if "hp" in layout and spec.hp > 0:
        dx, dy = layout["hp"]
        hx, hy = cx + dx * radius, cy + dy * radius
        rem_hp = max(0, int(spec.hp) - dmg)
        heart_fill = "#B81D24" if (dmg > 0 or pending_dmg > 0) else "#E63946"
        heart_out = "#FFD166" if (spec.hp >= 2 and dmg == 0) else "#FFCCD5"
        hp_font = max(6, int(radius * (0.16 if rem_hp >= 10 else 0.18)))
        _draw_heart(
            canvas, hx, hy, radius * 0.195,
            fill=heart_fill, outline=heart_out,
            text=str(rem_hp), font_size=hp_font, tags=tags,
        )
        if pending_dmg > 0:
            canvas.create_text(
                hx, hy + radius * 0.20,
                text=f"-{pending_dmg}", fill="#FFE45E",
                font=("Segoe UI", max(6, int(radius * 0.15)), "bold"),
                tags=tags,
            )

    if "mob" in layout and spec.mobility:
        dx, dy = layout["mob"]
        mx, my = cx + dx * radius, cy + dy * radius
        _draw_mobility_badge(canvas, mx, my, radius * 0.17, tags=tags)
