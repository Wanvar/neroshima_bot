"""
nhex.tools.render: pure-Python human-readable ASCII rendering for boards, hands,
actions, and battle logs.
"""
from __future__ import annotations

import numpy as np

from .. import defs
from ..tiles import (
    ATTACK_ROT,
    CAT_MODULE,
    CATEGORY,
    HP,
    INIT_MASK,
    IS_HQ,
    MOD_ENEMY_INIT_ROT,
    MOD_EXTRA_ACT_ROT,
    MOD_INIT_ROT,
    MOD_MEDIC_ROT,
    MOD_MELEE_ROT,
    MOD_QM_ROT,
    MOD_RANGED_ROT,
    MOD_SCOPER_ROT,
    MOD_TRANSPORT_ROT,
    NET_ROT,
    PIERCING_ROT,
    RANGED_ROT,
    SHIELD_ROT,
    TILE_NAMES,
)

_ANSI_RESET = "\x1b[0m"
_ANSI_RED = "\x1b[31m"
_ANSI_BLUE = "\x1b[34m"
_ANSI_DIM = "\x1b[90m"


def _init_label(tile_type: int) -> str:
    mask = int(INIT_MASK[tile_type])
    lvls = [lvl for lvl in range(defs.MAX_INITIATIVE + 1) if (mask >> lvl) & 1]
    if not lvls:
        return "--"
    if len(lvls) > 1:
        return f"{lvls[-1]}*"
    return f"{lvls[0]} "


def _atk_chars(tile_type: int, rot: int) -> list[str]:
    melee = ATTACK_ROT[tile_type, rot]
    ranged = RANGED_ROT[tile_type, rot]
    piercing = PIERCING_ROT[tile_type, rot]
    net = NET_ROT[tile_type, rot]
    shield = SHIELD_ROT[tile_type, rot]
    mod_conn = (
        MOD_MELEE_ROT[tile_type, rot]
        + MOD_RANGED_ROT[tile_type, rot]
        + MOD_INIT_ROT[tile_type, rot]
        + MOD_TRANSPORT_ROT[tile_type, rot]
        + MOD_MEDIC_ROT[tile_type, rot]
        + MOD_QM_ROT[tile_type, rot]
        + MOD_EXTRA_ACT_ROT[tile_type, rot]
        + MOD_ENEMY_INIT_ROT[tile_type, rot]
        + MOD_SCOPER_ROT[tile_type, rot]
    )
    chars = []
    for d in range(defs.N_DIRS):
        p = int(piercing[d])
        r = int(ranged[d])
        m = int(melee[d])
        n = int(net[d])
        s = int(shield[d])
        mc = int(mod_conn[d])
        if n > 0:
            chars.append("N")
        elif p > 0:
            chars.append("P" if p >= 2 else "p")
        elif r > 0:
            chars.append("R" if r >= 2 else "r")
        elif m > 0:
            chars.append(str(m))
        elif s > 0:
            chars.append("S")
        elif mc > 0 and CATEGORY[tile_type] == CAT_MODULE:
            chars.append("+")
        else:
            chars.append(" ")
    return chars


def _color_owner(owner: int, use_color: bool, dim: bool = False) -> str:
    label = f"P{owner}"
    if not use_color:
        return label
    if dim:
        return f"{_ANSI_DIM}{label}{_ANSI_RESET}"
    color = _ANSI_RED if owner == defs.OWNER_P1 else _ANSI_BLUE
    return f"{color}{label}{_ANSI_RESET}"


def render_board(
    cells: np.ndarray,
    prebattle_cells: np.ndarray | None = None,
    log: np.ndarray | None = None,
    log_count: int = 0,
    use_color: bool = True,
) -> str:
    """
    Render the 19-hex board as fixed-width ASCII.
    If `prebattle_cells` is given, tiles killed in the last battle are shown dimmed with `XX`.
    """
    ii = ["  "] * defs.N_CELLS
    mm = [[" "] * defs.N_DIRS for _ in range(defs.N_CELLS)]
    pp = ["  "] * defs.N_CELLS
    dd = ["  "] * defs.N_CELLS
    hp = ["  "] * defs.N_CELLS

    for c in range(defs.N_CELLS):
        t = int(cells[c, defs.COL_TYPE])
        died = False

        if t == defs.T_NONE and prebattle_cells is not None:
            pre_t = int(prebattle_cells[c, defs.COL_TYPE])
            if pre_t != defs.T_NONE:
                t = pre_t
                owner = int(prebattle_cells[c, defs.COL_OWNER])
                rot = int(prebattle_cells[c, defs.COL_ROT])
                rem_hp = 0
                died = True
            else:
                owner = defs.OWNER_NONE
                rot = 0
                rem_hp = 0
        else:
            owner = int(cells[c, defs.COL_OWNER])
            rot = int(cells[c, defs.COL_ROT])
            rem_hp = max(0, int(HP[t]) - int(cells[c, defs.COL_DMG])) if t != defs.T_NONE else 0

        if t == defs.T_NONE:
            # Show cell index on empty hexes for readability
            pp[c] = f"{_ANSI_DIM}{c:2d}{_ANSI_RESET}" if use_color else f"{c:2d}"
            continue

        pp[c] = _color_owner(owner, use_color=use_color, dim=died)
        if died:
            dd[c] = "XX"
        elif IS_HQ[t]:
            dd[c] = "HQ"
        elif CATEGORY[t] == CAT_MODULE:
            dd[c] = "MD"
        else:
            dd[c] = "  "

        ii[c] = _init_label(t)
        mm[c] = _atk_chars(t, rot)
        hp[c] = f"{rem_hp:2d}"

    board_str = (
        f"                             ________\n"
        f"                            /   {mm[0][0]}    \\\n"
        f"                           /{mm[0][5]}        {mm[0][1]}\\\n"
        f"                  ________/     {pp[0]}{dd[0]}   \\________\n"
        f"                 /   {mm[1][0]}    \\     {ii[0]}     /   {mm[2][0]}    \\\n"
        f"                /{mm[1][5]}        {mm[1][1]}\\{mm[0][4]}   {hp[0]}   {mm[0][2]}/{mm[2][5]}        {mm[2][1]}\\\n"
        f"       ________/     {pp[1]}{dd[1]}   \\___{mm[0][3]}____/     {pp[2]}{dd[2]}   \\________\n"
        f"      /   {mm[3][0]}    \\     {ii[1]}     /   {mm[4][0]}    \\     {ii[2]}     /   {mm[5][0]}    \\\n"
        f"     /{mm[3][5]}        {mm[3][1]}\\{mm[1][4]}   {hp[1]}   {mm[1][2]}/{mm[4][5]}        {mm[4][1]}\\{mm[2][4]}   {hp[2]}   {mm[2][2]}/{mm[5][5]}        {mm[5][1]}\\\n"
        f"    /     {pp[3]}{dd[3]}   \\___{mm[1][3]}____/     {pp[4]}{dd[4]}   \\___{mm[2][3]}____/     {pp[5]}{dd[5]}   \\\n"
        f"    \\     {ii[3]}     /   {mm[6][0]}    \\     {ii[4]}     /   {mm[7][0]}    \\     {ii[5]}     /\n"
        f"     \\{mm[3][4]}   {hp[3]}   {mm[3][2]}/{mm[6][5]}        {mm[6][1]}\\{mm[4][4]}   {hp[4]}   {mm[4][2]}/{mm[7][5]}        {mm[7][1]}\\{mm[5][4]}   {hp[5]}   {mm[5][2]}/\n"
        f"      \\___{mm[3][3]}____/     {pp[6]}{dd[6]}   \\___{mm[4][3]}____/     {pp[7]}{dd[7]}   \\___{mm[5][3]}____/\n"
        f"      /   {mm[8][0]}    \\     {ii[6]}     /   {mm[9][0]}    \\     {ii[7]}     /   {mm[10][0]}    \\\n"
        f"     /{mm[8][5]}        {mm[8][1]}\\{mm[6][4]}   {hp[6]}   {mm[6][2]}/{mm[9][5]}        {mm[9][1]}\\{mm[7][4]}   {hp[7]}   {mm[7][2]}/{mm[10][5]}        {mm[10][1]}\\\n"
        f"    /     {pp[8]}{dd[8]}   \\___{mm[6][3]}____/     {pp[9]}{dd[9]}   \\___{mm[7][3]}____/     {pp[10]}{dd[10]}   \\\n"
        f"    \\     {ii[8]}     /   {mm[11][0]}    \\     {ii[9]}     /   {mm[12][0]}    \\     {ii[10]}     /\n"
        f"     \\{mm[8][4]}   {hp[8]}   {mm[8][2]}/{mm[11][5]}        {mm[11][1]}\\{mm[9][4]}   {hp[9]}   {mm[9][2]}/{mm[12][5]}        {mm[12][1]}\\{mm[10][4]}   {hp[10]}   {mm[10][2]}/\n"
        f"      \\___{mm[8][3]}____/     {pp[11]}{dd[11]}   \\___{mm[9][3]}____/     {pp[12]}{dd[12]}   \\___{mm[10][3]}____/\n"
        f"      /   {mm[13][0]}    \\     {ii[11]}     /   {mm[14][0]}    \\     {ii[12]}     /   {mm[15][0]}    \\\n"
        f"     /{mm[13][5]}        {mm[13][1]}\\{mm[11][4]}   {hp[11]}   {mm[11][2]}/{mm[14][5]}        {mm[14][1]}\\{mm[12][4]}   {hp[12]}   {mm[12][2]}/{mm[15][5]}        {mm[15][1]}\\\n"
        f"    /     {pp[13]}{dd[13]}   \\___{mm[11][3]}____/     {pp[14]}{dd[14]}   \\___{mm[12][3]}____/     {pp[15]}{dd[15]}   \\\n"
        f"    \\     {ii[13]}     /   {mm[16][0]}    \\     {ii[14]}     /   {mm[17][0]}    \\     {ii[15]}     /\n"
        f"     \\{mm[13][4]}   {hp[13]}   {mm[13][2]}/{mm[16][5]}        {mm[16][1]}\\{mm[14][4]}   {hp[14]}   {mm[14][2]}/{mm[17][5]}        {mm[17][1]}\\{mm[15][4]}   {hp[15]}   {mm[15][2]}/\n"
        f"      \\___{mm[13][3]}____/     {pp[16]}{dd[16]}   \\___{mm[14][3]}____/     {pp[17]}{dd[17]}   \\___{mm[15][3]}____/\n"
        f"               \\     {ii[16]}     /   {mm[18][0]}    \\     {ii[17]}     /\n"
        f"                \\{mm[16][4]}   {hp[16]}   {mm[16][2]}/{mm[18][5]}        {mm[18][1]}\\{mm[17][4]}   {hp[17]}   {mm[17][2]}/\n"
        f"                 \\___{mm[16][3]}____/     {pp[18]}{dd[18]}   \\___{mm[17][3]}____/\n"
        f"                          \\     {ii[18]}     /\n"
        f"                           \\{mm[18][4]}   {hp[18]}   {mm[18][2]}/\n"
        f"                            \\___{mm[18][3]}____/"
    )

    if log is not None and log_count > 0:
        return f"{board_str}\n\n{format_log(log, log_count)}"
    return board_str


def render_hand(names: list[str]) -> str:
    if not names:
        return "[empty]"
    return "[" + ", ".join(f"{i}: {name}" for i, name in enumerate(names)) + "]"


def format_log(log: np.ndarray, log_count: int) -> str:
    if log_count <= 0:
        return "(no battle events)"
    lines = []
    for k in range(log_count):
        ev = int(log[k, 0])
        rnd = int(log[k, 1])
        if ev == defs.EV_HIT:
            src, d, dst, dmg = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[INIT {rnd}] MELEE  cell {src:2d} --(d={d}, dmg={dmg})--> cell {dst:2d}")
        elif ev == defs.EV_HIT_RANGED:
            src, d, dst, dmg = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[INIT {rnd}] RANGED cell {src:2d} ==(d={d}, dmg={dmg})==> cell {dst:2d}")
        elif ev == defs.EV_HIT_PIERCING:
            src, d, dst, dmg = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[INIT {rnd}] PIERCE cell {src:2d} >>(d={d}, dmg={dmg})>>> cell {dst:2d}")
        elif ev == defs.EV_DEATH:
            cell, owner, hp, dmg = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[INIT {rnd}] DEATH cell {cell:2d} (P{owner}, hp={hp}, dmg={dmg})")
        elif ev == defs.EV_MEDIC:
            med, owner, saved, ign = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[INIT {rnd}] MEDIC cell {med:2d} (P{owner}) saved cell {saved:2d} (ignored {ign} dmg)")
        elif ev == defs.EV_EXPLOSION:
            src, d, dst, dmg = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[INIT {rnd}] EXPLODE cell {src:2d} ***(dmg={dmg})***> cell {dst:2d}")
        elif ev == defs.EV_BOMB:
            src, d, dst, dmg = int(log[k, 2]), int(log[k, 3]), int(log[k, 4]), int(log[k, 5])
            lines.append(f"[BOMB]   center {src:2d} ***(dmg={dmg})***> cell {dst:2d}")
        else:
            lines.append(f"[INIT {rnd}] UNKNOWN_EVENT({ev})")
    return "\n".join(lines)


def format_action(action: np.ndarray, hand_names: list[str]) -> str:
    kind = int(action[defs.ACT_KIND])
    hand_idx = int(action[defs.ACT_HAND])
    cell = int(action[defs.ACT_CELL])
    rot = int(action[defs.ACT_ROT])

    tile = hand_names[hand_idx] if 0 <= hand_idx < len(hand_names) else "?"

    if kind == defs.ACT_DISCARD:
        return f"DISCARD [{hand_idx}] {tile}"
    if kind == defs.ACT_PLACE:
        return f"PLACE [{hand_idx}] {tile} @ cell {cell} rot {rot}"
    if kind == defs.ACT_TOKEN:
        return f"TOKEN [{hand_idx}] {tile}"
    if kind == defs.ACT_END:
        return "END / SKIP"
    if kind == defs.ACT_SELECT:
        return f"CELL {cell}"
    if kind == defs.ACT_MOVE:
        return f"MOVE/DIR -> cell {cell} rot/dir {rot}"
    return f"UNKNOWN({kind}, {hand_idx}, {cell}, {rot})"
