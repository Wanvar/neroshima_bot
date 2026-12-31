"""
nhex.engine.battle: Engine v5 Numba-compiled board modifiers & battle engine
for all 4 base Neuroshima Hex 3.0 armies (Hegemony, Borgo, Moloch, Outpost).

Key mechanics implemented:
  * Directional Net solver (NH 3.0 p. 12: mutual 2-cycles & cycles cancel; chains propagate)
  * Outpost Scoper module hijacking (effective `mod_owner[19]` flips connected enemy modules)
  * Directional Modules & HQ auras (+melee, +ranged, +init, -enemy_init Saboteur,
    Transport, Medic, Quartermaster, Mother / Outpost HQ extra_act, global Recon Center)
  * Ranged shots pass through friendlies; Armor reduces Ranged AND Gauss by 1 (Gauss continues!)
  * HQ never damages another HQ (melee or Quartermaster ranged)
  * Resumable Battle State Machine (`battle_resume`): pauses cleanly on Clown Explosion,
    Quartermaster conversion, and multi-choice mandatory Medic (auto-resolves unique Medic!)
  * Shared `resolve_nonbattle_medics_and_deaths`: handles Bomb (7-hex blast) & Sniper/Grenade
    with full dual-player mandatory Medic support
  * Fast atomic `fast_battle`: non-pausing battle simulation for HeuristicBot / SearchBot
"""
import numpy as np
from numba import njit

from .. import board, defs
from ..tiles import (
    ATTACK_ROT,
    CAT_HQ,
    CAT_MODULE,
    CAT_UNIT,
    CATEGORY,
    HAS_ENEMY_INIT,
    HAS_EXTRA_ACT,
    HAS_MEDIC,
    HAS_MELEE,
    HAS_MOD_INIT,
    HAS_MOD_MELEE,
    HAS_MOD_RANGED,
    HAS_NET,
    HAS_PIERCING,
    HAS_QM,
    HAS_RANGED,
    HAS_SCOPER,
    HAS_SHIELD,
    HAS_TRANSPORT,
    HP,
    INIT_MASK,
    IS_CLOWN,
    IS_RECON,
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
)


# --------------------------------------------------------------------------- #
# Shared board modifier solver (used by battle, rules, encoder, heuristic, GUI)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _u8_to_i8(v: int) -> int:
    v = v & 0xFF
    return v - 256 if v >= 128 else v


@njit(cache=True, nogil=True)
def pending_attack_slot(tile_type: int, init_bonus: int, extra_act: int, flags_u8: int, rnd: int) -> int:
    """
    Exact per-slot initiative tracker (NH 3.0 p. 12, 15-16):
      * slot 0 (CFLAG_ACT_SLOT0): 1st natural attack (highest base initiative)
      * slot 1 (CFLAG_ACT_SLOT1): 2nd natural attack (lower base initiative, e.g. HMG/Stormtrooper/Mobile Armor)
      * slot 2 (CFLAG_ACT_EXTRA): extra attack (Mother / Outpost HQ) at min_nat - 1 (lost if min_nat == 0)
    Returns the unused slot index (0, 1, or 2) whose CURRENT effective initiative equals `rnd`,
    or -1 if this tile does not act at `rnd`.
    Prevents any already-used attack slot from firing again if initiative drops mid-battle (e.g. losing Scout).
    """
    base = int(INIT_MASK[tile_type])
    if base == 0:
        return -1

    nat0 = -1
    nat1 = -1
    for lvl in range(defs.MAX_INITIATIVE, -1, -1):
        if (base >> lvl) & 1:
            if nat0 < 0:
                nat0 = lvl
            else:
                nat1 = lvl
                break
    if nat0 < 0:
        return -1

    i0 = nat0 + init_bonus
    if i0 < 0:
        i0 = 0
    elif i0 > defs.MAX_INITIATIVE:
        i0 = defs.MAX_INITIATIVE

    i1 = -1
    if nat1 >= 0:
        i1 = nat1 + init_bonus
        if i1 < 0:
            i1 = 0
        elif i1 > defs.MAX_INITIATIVE:
            i1 = defs.MAX_INITIATIVE

    if (flags_u8 & defs.CFLAG_ACT_SLOT0) == 0 and i0 == rnd:
        return 0
    if i1 >= 0 and (flags_u8 & defs.CFLAG_ACT_SLOT1) == 0 and i1 == rnd:
        return 1

    if extra_act > 0 and (flags_u8 & defs.CFLAG_ACT_EXTRA) == 0:
        min_nat = i1 if i1 >= 0 else i0
        if min_nat > 0 and (min_nat - 1) == rnd:
            return 2

    return -1


@njit(cache=True, nogil=True)
def eff_init_mask(tile_type: int, init_bonus: int, extra_act: int = 0) -> int:
    """
    Shift every base initiative bit of `tile_type` by `init_bonus` (clamped 0..MAX_INITIATIVE),
    then append `extra_act` additional initiative levels below the lowest active level
    (Mother Module / Outpost HQ rule, NH 3.0 p. 15-16: extra action lost if min level is 0).
    """
    base = int(INIT_MASK[tile_type])
    if base == 0:
        return 0
    if init_bonus == 0:
        out = base
    else:
        out = 0
        for lvl in range(defs.MAX_INITIATIVE + 1):
            if (base >> lvl) & 1:
                nl = lvl + init_bonus
                if nl < 0:
                    nl = 0
                elif nl > defs.MAX_INITIATIVE:
                    nl = defs.MAX_INITIATIVE
                out |= 1 << nl

    if extra_act > 0 and out > 0:
        for _ in range(extra_act):
            min_lvl = -1
            for lvl in range(defs.MAX_INITIATIVE + 1):
                if (out >> lvl) & 1:
                    min_lvl = lvl
                    break
            if min_lvl > 0:
                out |= 1 << (min_lvl - 1)
            else:
                break
    return out


@njit(cache=True, nogil=True)
def compute_board_modifiers(
    cells,
    is_netted,
    buff_melee,
    buff_ranged,
    buff_init,
    has_transport,
    has_medic,
    has_qm,
    extra_act,
    mod_owner,
    has_recon,
):
    """
    Compute effective net status, Scoper-hijacked module ownership, Recon aura,
    and module/HQ bonuses for all 19 cells.
    Output arrays:
      * is_netted .. mod_owner : int8[N_CELLS]
      * has_recon              : int8[3] (indexed by OWNER_P1=1, OWNER_P2=2)
    """
    for c in range(defs.N_CELLS):
        is_netted[c] = 0
        buff_melee[c] = 0
        buff_ranged[c] = 0
        buff_init[c] = 0
        has_transport[c] = 0
        has_medic[c] = 0
        has_qm[c] = 0
        extra_act[c] = 0
        mod_owner[c] = cells[c, defs.COL_OWNER]
    has_recon[0] = 0
    has_recon[1] = 0
    has_recon[2] = 0

    # --- 1. Resolve Nets (NH 3.0 p. 12: mutual pairs & cycles CANCEL; acyclic chains propagate) ---
    net_edge = np.zeros((defs.N_CELLS, defs.N_CELLS), dtype=np.int8)
    has_any_net_edge = False
    for c in range(defs.N_CELLS):
        t = cells[c, defs.COL_TYPE]
        if t == defs.T_NONE or HAS_NET[t] == 0:
            continue
        rot = cells[c, defs.COL_ROT]
        own = cells[c, defs.COL_OWNER]
        enemy = defs.OWNER_P2 if own == defs.OWNER_P1 else defs.OWNER_P1
        for d in range(defs.N_DIRS):
            if NET_ROT[t, rot, d] == 0:
                continue
            nb = board.NEIGHBORS[c, d]
            if nb >= 0 and cells[nb, defs.COL_OWNER] == enemy:
                net_edge[c, nb] = 1
                has_any_net_edge = True

    if has_any_net_edge:
        resolved = np.zeros(defs.N_CELLS, dtype=np.int8)
        for pass_idx in range(2):
            while True:
                progressed = False
                for u in range(defs.N_CELLS):
                    if resolved[u] != 0:
                        continue
                    in_deg = 0
                    for src in range(defs.N_CELLS):
                        if net_edge[src, u] != 0:
                            in_deg += 1
                            break
                    if in_deg == 0:
                        resolved[u] = 1
                        progressed = True
                        for v in range(defs.N_CELLS):
                            if net_edge[u, v] != 0:
                                net_edge[u, v] = 0
                                is_netted[v] = 1
                                for w in range(defs.N_CELLS):
                                    net_edge[v, w] = 0
                if not progressed:
                    break

            if pass_idx == 1:
                break

            rem_edges = False
            for u in range(defs.N_CELLS):
                for v in range(defs.N_CELLS):
                    if net_edge[u, v] != 0:
                        rem_edges = True
                        break
                if rem_edges:
                    break
            if not rem_edges:
                break

            reach = np.zeros((defs.N_CELLS, defs.N_CELLS), dtype=np.int8)
            for u in range(defs.N_CELLS):
                for v in range(defs.N_CELLS):
                    reach[u, v] = net_edge[u, v]
            for k in range(defs.N_CELLS):
                for i in range(defs.N_CELLS):
                    if reach[i, k] != 0:
                        for j in range(defs.N_CELLS):
                            if reach[k, j] != 0:
                                reach[i, j] = 1
            for u in range(defs.N_CELLS):
                for v in range(defs.N_CELLS):
                    if net_edge[u, v] != 0 and reach[v, u] != 0:
                        net_edge[u, v] = 0

    # --- 1.5. Resolve Outpost Scoper (NH 3.0 p. 15: hijacks connected enemy modules!) ---
    for c in range(defs.N_CELLS):
        t = cells[c, defs.COL_TYPE]
        if t == defs.T_NONE or is_netted[c] != 0 or HAS_SCOPER[t] == 0:
            continue
        rot = cells[c, defs.COL_ROT]
        own = cells[c, defs.COL_OWNER]
        enemy = defs.OWNER_P2 if own == defs.OWNER_P1 else defs.OWNER_P1
        for d in range(defs.N_DIRS):
            if MOD_SCOPER_ROT[t, rot, d] == 0:
                continue
            nb = board.NEIGHBORS[c, d]
            if nb < 0 or cells[nb, defs.COL_OWNER] != enemy:
                continue
            nb_t = cells[nb, defs.COL_TYPE]
            if CATEGORY[nb_t] == CAT_MODULE and HAS_SCOPER[nb_t] == 0:
                mod_owner[nb] = own

    # --- 2. Resolve Directional Modules, HQ Auras & Global Recon Center ---
    for c in range(defs.N_CELLS):
        t = cells[c, defs.COL_TYPE]
        if t == defs.T_NONE or is_netted[c] != 0:
            continue

        eff_own = int(mod_owner[c])
        if IS_RECON[t] != 0:
            has_recon[eff_own] = 1

        if (
            HAS_MOD_MELEE[t] == 0
            and HAS_MOD_RANGED[t] == 0
            and HAS_MOD_INIT[t] == 0
            and HAS_TRANSPORT[t] == 0
            and HAS_MEDIC[t] == 0
            and HAS_QM[t] == 0
            and HAS_EXTRA_ACT[t] == 0
            and HAS_ENEMY_INIT[t] == 0
        ):
            continue

        rot = cells[c, defs.COL_ROT]
        eff_enemy = defs.OWNER_P2 if eff_own == defs.OWNER_P1 else defs.OWNER_P1

        for d in range(defs.N_DIRS):
            nb = board.NEIGHBORS[c, d]
            if nb < 0:
                continue
            nb_t = cells[nb, defs.COL_TYPE]
            nb_cat = CATEGORY[nb_t]
            if nb_cat != CAT_UNIT and nb_cat != CAT_HQ and nb_cat != CAT_MODULE:
                continue

            nb_own = int(cells[nb, defs.COL_OWNER])
            if nb_own == eff_own:
                if HAS_TRANSPORT[t] and MOD_TRANSPORT_ROT[t, rot, d] > 0:
                    has_transport[nb] = 1
                if HAS_MEDIC[t] and MOD_MEDIC_ROT[t, rot, d] > 0:
                    has_medic[nb] = 1
                if nb_cat == CAT_UNIT or nb_cat == CAT_HQ:
                    if HAS_MOD_MELEE[t]:
                        buff_melee[nb] += MOD_MELEE_ROT[t, rot, d]
                    if HAS_MOD_RANGED[t]:
                        buff_ranged[nb] += MOD_RANGED_ROT[t, rot, d]
                    if HAS_MOD_INIT[t]:
                        buff_init[nb] += MOD_INIT_ROT[t, rot, d]
                    if HAS_QM[t] and MOD_QM_ROT[t, rot, d] > 0:
                        has_qm[nb] = 1
                    if HAS_EXTRA_ACT[t]:
                        extra_act[nb] += MOD_EXTRA_ACT_ROT[t, rot, d]
            elif nb_own == eff_enemy and HAS_ENEMY_INIT[t] and (nb_cat == CAT_UNIT or nb_cat == CAT_HQ):
                buff_init[nb] -= MOD_ENEMY_INIT_ROT[t, rot, d]


# --------------------------------------------------------------------------- #
# Shared hit helpers
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _record_pending_hit(pending_dmg, log, log_pos, cap, ev_kind, rnd, src, d, tgt, atk):
    if atk <= 0:
        return log_pos
    nd = int(pending_dmg[tgt]) + int(atk)
    if nd > 127:
        nd = 127
    pending_dmg[tgt] = nd
    if log_pos < cap:
        log[log_pos, 0] = ev_kind
        log[log_pos, 1] = rnd
        log[log_pos, 2] = src
        log[log_pos, 3] = d
        log[log_pos, 4] = tgt
        log[log_pos, 5] = atk
        log_pos += 1
    return log_pos


@njit(cache=True, nogil=True)
def _fire_ranged_ray(cells, pending_dmg, log, log_pos, cap, rnd, src, d, enemy, atk):
    """Ranged shot: passes through friendlies, hits first enemy; Shield reduces dmg by 1. HQ never hurts HQ."""
    rlen = board.RAY_LEN[src, d]
    opp_d = (d + 3) % defs.N_DIRS
    src_is_hq = CATEGORY[cells[src, defs.COL_TYPE]] == CAT_HQ
    for step in range(rlen):
        tgt = board.RAYS[src, d, step]
        if cells[tgt, defs.COL_OWNER] == enemy:
            tgt_t = cells[tgt, defs.COL_TYPE]
            if src_is_hq and CATEGORY[tgt_t] == CAT_HQ:
                break
            eff_atk = int(atk)
            if HAS_SHIELD[tgt_t] and SHIELD_ROT[tgt_t, cells[tgt, defs.COL_ROT], opp_d] > 0:
                eff_atk -= 1
                if eff_atk < 0:
                    eff_atk = 0
            if eff_atk > 0:
                log_pos = _record_pending_hit(
                    pending_dmg, log, log_pos, cap, defs.EV_HIT_RANGED, rnd, src, d, tgt, eff_atk
                )
            break
    return log_pos


@njit(cache=True, nogil=True)
def _fire_melee(cells, pending_dmg, log, log_pos, cap, rnd, src, d, enemy, atk):
    tgt = board.NEIGHBORS[src, d]
    if tgt >= 0 and cells[tgt, defs.COL_OWNER] == enemy:
        if CATEGORY[cells[src, defs.COL_TYPE]] == CAT_HQ and CATEGORY[cells[tgt, defs.COL_TYPE]] == CAT_HQ:
            return log_pos
        log_pos = _record_pending_hit(
            pending_dmg, log, log_pos, cap, defs.EV_HIT, rnd, src, d, tgt, atk
        )
    return log_pos


@njit(cache=True, nogil=True)
def _compute_level_hits(
    cells, rnd, is_netted, buff_melee, buff_ranged, buff_init, extra_act, pending_dmg, log, log_pos, cap
):
    """
    Accumulate all simultaneous attacks at initiative level `rnd` into `pending_dmg`.
    NOTE: Attack-slot usage bits & CFLAG_QM_DIR_MASK are finalized in `_mark_level_acted_and_clear_qm`
    at BSUB_DEATH (after Medics resolve) so `apply_medic_save` can reconstruct exact single-edge attacks.
    """
    for c in range(defs.N_CELLS):
        pending_dmg[c] = 0
        fl = (int(cells[c, defs.COL_FLAGS]) & 0xFF) & (~defs.CFLAG_MEDIC_SAVED & 0xFF)
        cells[c, defs.COL_FLAGS] = _u8_to_i8(fl)

    for c in range(defs.N_CELLS):
        t = cells[c, defs.COL_TYPE]
        if t == defs.T_NONE or is_netted[c] != 0:
            continue
        flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
        ea = int(extra_act[c])
        if pending_attack_slot(t, int(buff_init[c]), ea, flags, rnd) < 0:
            continue

        rot = cells[c, defs.COL_ROT]
        owner = cells[c, defs.COL_OWNER]
        enemy = defs.OWNER_P2 if owner == defs.OWNER_P1 else defs.OWNER_P1
        qm_raw = (flags & defs.CFLAG_QM_DIR_MASK) >> defs.CFLAG_QM_DIR_SHIFT
        qm_dir = qm_raw - 1  # -1 if none, 0..5 for QM, 6 (raw=7) for Clown explode or QM skip!

        # 0. Moloch Clown Explosion (NH 3.0 p. 9, 16):
        #    1 unbuffable, unshieldable wound to ALL 6 neighbors (friendly + enemy, incl. HQs).
        #    Clown is discarded and CANNOT be saved by any Medic!
        if IS_CLOWN[t] != 0 and qm_raw == defs.CFLAG_CLOWN_EXPLODE_RAW:
            for d in range(defs.N_DIRS):
                nb = board.NEIGHBORS[c, d]
                if nb >= 0 and cells[nb, defs.COL_TYPE] != defs.T_NONE:
                    log_pos = _record_pending_hit(
                        pending_dmg, log, log_pos, cap, defs.EV_EXPLOSION, rnd, c, d, nb, 1
                    )
            pending_dmg[c] = 127
            cells[c, defs.COL_FLAGS] = _u8_to_i8(flags | defs.CFLAG_MEDIC_SAVED)
            continue

        bm = int(buff_melee[c])
        br = int(buff_ranged[c])

        # 1. Melee attacks (or converted Melee -> Ranged via Quartermaster; stacks bm + br per p. 18)
        if HAS_MELEE[t]:
            for d in range(defs.ATTACKS_LEN):
                base_atk = int(ATTACK_ROT[t, rot, d])
                if base_atk == 0:
                    continue
                if d == qm_dir:
                    atk = base_atk + bm + br
                    if atk > 0:
                        log_pos = _fire_ranged_ray(cells, pending_dmg, log, log_pos, cap, rnd, c, d, enemy, atk)
                else:
                    atk = base_atk + bm
                    if atk > 0:
                        log_pos = _fire_melee(cells, pending_dmg, log, log_pos, cap, rnd, c, d, enemy, atk)

        # 2. Ranged attacks (or converted Ranged -> Melee via Quartermaster if no melee on d)
        if HAS_RANGED[t]:
            for d in range(defs.ATTACKS_LEN):
                base_atk = int(RANGED_ROT[t, rot, d])
                if base_atk == 0:
                    continue
                if d == qm_dir and ATTACK_ROT[t, rot, d] == 0:
                    atk = base_atk + bm + br
                    if atk > 0:
                        log_pos = _fire_melee(cells, pending_dmg, log, log_pos, cap, rnd, c, d, enemy, atk)
                else:
                    atk = base_atk + br
                    if atk > 0:
                        log_pos = _fire_ranged_ray(cells, pending_dmg, log, log_pos, cap, rnd, c, d, enemy, atk)

        # 3. Gauss / Piercing attacks (NH 3.0 p. 9, 16):
        #    Hits ALL enemies along ray; ignores +ranged buffs; Armor reduces hit by 1, ray STILL continues!
        if HAS_PIERCING[t]:
            for d in range(defs.ATTACKS_LEN):
                base_atk = int(PIERCING_ROT[t, rot, d])
                if base_atk == 0:
                    continue
                rlen = board.RAY_LEN[c, d]
                opp_d = (d + 3) % defs.N_DIRS
                for step in range(rlen):
                    tgt = board.RAYS[c, d, step]
                    if cells[tgt, defs.COL_OWNER] == enemy:
                        tgt_t = cells[tgt, defs.COL_TYPE]
                        eff_atk = base_atk
                        if HAS_SHIELD[tgt_t] and SHIELD_ROT[tgt_t, cells[tgt, defs.COL_ROT], opp_d] > 0:
                            eff_atk -= 1
                            if eff_atk < 0:
                                eff_atk = 0
                        if eff_atk > 0:
                            log_pos = _record_pending_hit(
                                pending_dmg, log, log_pos, cap, defs.EV_HIT_PIERCING, rnd, c, d, tgt, eff_atk
                            )

    return log_pos


@njit(cache=True, nogil=True)
def _mark_level_acted_and_clear_qm(cells, rnd: int, is_netted, buff_init, extra_act):
    """Mark used attack slot (SLOT0/SLOT1/EXTRA) for every unit that acted at `rnd` and clear per-phase QM/Clown dir bits."""
    for c in range(defs.N_CELLS):
        t = int(cells[c, defs.COL_TYPE])
        if t == defs.T_NONE:
            continue
        flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
        if is_netted[c] == 0:
            slot = pending_attack_slot(t, int(buff_init[c]), int(extra_act[c]), flags, rnd)
            if slot == 0:
                flags |= defs.CFLAG_ACT_SLOT0
            elif slot == 1:
                flags |= defs.CFLAG_ACT_SLOT1
            elif slot == 2:
                flags |= defs.CFLAG_ACT_EXTRA
        flags &= ~defs.CFLAG_QM_DIR_MASK & 0xFF
        cells[c, defs.COL_FLAGS] = _u8_to_i8(flags)


@njit(cache=True, nogil=True)
def apply_pending_and_deaths(cells, pending_dmg, rnd, log, log_pos, cap):
    for c in range(defs.N_CELLS):
        t = cells[c, defs.COL_TYPE]
        if t == defs.T_NONE:
            pending_dmg[c] = 0
            continue
        pd = int(pending_dmg[c])
        pending_dmg[c] = 0
        fl = (int(cells[c, defs.COL_FLAGS]) & 0xFF) & (~defs.CFLAG_MEDIC_SAVED & 0xFF)
        cells[c, defs.COL_FLAGS] = _u8_to_i8(fl)
        if pd > 0:
            nd = int(cells[c, defs.COL_DMG]) + pd
            if nd > 127:
                nd = 127
            cells[c, defs.COL_DMG] = nd

        if cells[c, defs.COL_DMG] >= HP[t]:
            if log_pos < cap:
                log[log_pos, 0] = defs.EV_DEATH
                log[log_pos, 1] = rnd
                log[log_pos, 2] = c
                log[log_pos, 3] = cells[c, defs.COL_OWNER]
                log[log_pos, 4] = HP[t]
                log[log_pos, 5] = cells[c, defs.COL_DMG]
                log_pos += 1
            for k in range(defs.CELL_BYTES):
                cells[c, k] = 0
    return log_pos


# --------------------------------------------------------------------------- #
# Medic, Quartermaster & Clown eligibility helpers
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _single_attack_cancel_amount(
    cells,
    pending,
    target_cell: int,
    rnd: int,
    is_netted,
    buff_melee,
    buff_ranged,
    buff_init,
    extra_act,
    in_battle: bool,
) -> int:
    """
    Compute wounds canceled by ONE Medic save on `target_cell`:
      * Outside battle (Sniper / Grenade / Bomb): entire `pending[target_cell]` is one attack.
      * In battle (NH 3.0 p. 12): cancels ALL wounds from ONE attack of ONE enemy
        (one attacker, one edge, one initiative phase; Universal Soldier's melee + ranged
        on the same edge count as ONE attack). When multiple attacks hit `target_cell` in `rnd`,
        cancels the largest remaining single-edge attack (strictly dominant in base 4 armies).
    """
    cur_pd = int(pending[target_cell])
    if cur_pd <= 0 or (not in_battle):
        return cur_pd

    atks = np.empty(defs.N_CELLS * defs.N_DIRS, dtype=np.int16)
    n_atks = 0
    total_dmg = 0

    tgt_own = int(cells[target_cell, defs.COL_OWNER])
    tgt_t = int(cells[target_cell, defs.COL_TYPE])
    tgt_rot = int(cells[target_cell, defs.COL_ROT])
    tgt_is_hq = CATEGORY[tgt_t] == CAT_HQ

    for src in range(defs.N_CELLS):
        t = int(cells[src, defs.COL_TYPE])
        if t == defs.T_NONE or is_netted[src] != 0:
            continue
        flags = int(cells[src, defs.COL_FLAGS]) & 0xFF
        if pending_attack_slot(t, int(buff_init[src]), int(extra_act[src]), flags, rnd) < 0:
            continue

        qm_raw = (flags & defs.CFLAG_QM_DIR_MASK) >> defs.CFLAG_QM_DIR_SHIFT
        qm_dir = qm_raw - 1

        # 0. Clown explosion (hits ALL 6 neighbors, incl. friendly & HQ, 1 dmg per edge)
        if IS_CLOWN[t] != 0 and qm_raw == defs.CFLAG_CLOWN_EXPLODE_RAW:
            for d in range(defs.N_DIRS):
                if board.NEIGHBORS[src, d] == target_cell:
                    atks[n_atks] = 1
                    n_atks += 1
                    total_dmg += 1
            continue

        src_own = int(cells[src, defs.COL_OWNER])
        enemy = defs.OWNER_P2 if src_own == defs.OWNER_P1 else defs.OWNER_P1
        if enemy != tgt_own:
            continue

        rot = int(cells[src, defs.COL_ROT])
        bm = int(buff_melee[src])
        br = int(buff_ranged[src])
        src_is_hq = CATEGORY[t] == CAT_HQ

        for d in range(defs.N_DIRS):
            edge_dmg = 0
            opp_d = (d + 3) % defs.N_DIRS
            has_sh = HAS_SHIELD[tgt_t] != 0 and SHIELD_ROT[tgt_t, tgt_rot, opp_d] > 0

            # 1. Melee (or QM Melee -> Ranged)
            if HAS_MELEE[t]:
                base_m = int(ATTACK_ROT[t, rot, d])
                if base_m > 0:
                    if d == qm_dir:
                        atk = base_m + bm + br
                        if atk > 0 and not (src_is_hq and tgt_is_hq):
                            rlen = board.RAY_LEN[src, d]
                            for step in range(rlen):
                                c_ray = board.RAYS[src, d, step]
                                if cells[c_ray, defs.COL_OWNER] == enemy:
                                    if c_ray == target_cell:
                                        eff = atk - 1 if has_sh else atk
                                        if eff > 0:
                                            edge_dmg += eff
                                    break
                    else:
                        if board.NEIGHBORS[src, d] == target_cell and not (src_is_hq and tgt_is_hq):
                            atk = base_m + bm
                            if atk > 0:
                                edge_dmg += atk

            # 2. Ranged (or QM Ranged -> Melee if no melee on d)
            if HAS_RANGED[t]:
                base_r = int(RANGED_ROT[t, rot, d])
                if base_r > 0:
                    if d == qm_dir and ATTACK_ROT[t, rot, d] == 0:
                        if board.NEIGHBORS[src, d] == target_cell and not (src_is_hq and tgt_is_hq):
                            atk = base_r + bm + br
                            if atk > 0:
                                edge_dmg += atk
                    else:
                        atk = base_r + br
                        if atk > 0 and not (src_is_hq and tgt_is_hq):
                            rlen = board.RAY_LEN[src, d]
                            for step in range(rlen):
                                c_ray = board.RAYS[src, d, step]
                                if cells[c_ray, defs.COL_OWNER] == enemy:
                                    if c_ray == target_cell:
                                        eff = atk - 1 if has_sh else atk
                                        if eff > 0:
                                            edge_dmg += eff
                                    break

            # 3. Piercing / Gauss (hits ALL enemies on ray, no +ranged buff, Shield reduces by 1)
            if HAS_PIERCING[t]:
                base_p = int(PIERCING_ROT[t, rot, d])
                if base_p > 0:
                    rlen = board.RAY_LEN[src, d]
                    for step in range(rlen):
                        if board.RAYS[src, d, step] == target_cell:
                            eff = base_p - 1 if has_sh else base_p
                            if eff > 0:
                                edge_dmg += eff
                            break

            if edge_dmg > 0:
                atks[n_atks] = edge_dmg
                n_atks += 1
                total_dmg += edge_dmg

    if n_atks <= 1:
        return cur_pd

    # Insertion sort descending (n_atks is tiny)
    for i in range(1, n_atks):
        key = atks[i]
        j = i - 1
        while j >= 0 and atks[j] < key:
            atks[j + 1] = atks[j]
            j -= 1
        atks[j + 1] = key

    already_removed = total_dmg - cur_pd
    if already_removed < 0:
        already_removed = 0
    idx = 0
    while idx < n_atks and already_removed > 0:
        if already_removed >= int(atks[idx]):
            already_removed -= int(atks[idx])
            idx += 1
        else:
            break
    if idx < n_atks:
        cancel = int(atks[idx])
        return cancel if cancel <= cur_pd else cur_pd
    return cur_pd


@njit(cache=True, nogil=True)
def _resolve_medic_chain_victim(cells, pending, is_netted, mod_owner, medic_cell: int) -> int:
    """
    NH 3.0 p. 12: If Medic M1 protects U and another living, non-netted, non-lethally-wounded
    Medic M2 protects M1 (U <- M1 <- M2), M2 is discarded instead of M1.
    Follows the chain until the terminal Medic (guarded against mutual Medic cycles).
    """
    visited = np.zeros(defs.N_CELLS, dtype=np.int8)
    sac = medic_cell
    visited[sac] = 1
    while True:
        sac_own = int(cells[sac, defs.COL_OWNER])
        next_m = -1
        for m2 in range(defs.N_CELLS):
            if visited[m2] != 0:
                continue
            t2 = int(cells[m2, defs.COL_TYPE])
            if t2 == defs.T_NONE or HAS_MEDIC[t2] == 0 or is_netted[m2] != 0:
                continue
            if int(mod_owner[m2]) != sac_own:
                continue
            if int(cells[m2, defs.COL_DMG]) + int(pending[m2]) >= HP[t2]:
                continue
            rot2 = int(cells[m2, defs.COL_ROT])
            for d in range(defs.N_DIRS):
                if MOD_MEDIC_ROT[t2, rot2, d] > 0 and board.NEIGHBORS[m2, d] == sac:
                    next_m = m2
                    break
            if next_m >= 0:
                break
        if next_m < 0:
            break
        sac = next_m
        visited[sac] = 1
    return sac


@njit(cache=True, nogil=True)
def apply_medic_save(
    cells,
    pending,
    medic_cell: int,
    target_cell: int,
    rnd: int,
    is_netted,
    buff_melee,
    buff_ranged,
    buff_init,
    extra_act,
    mod_owner,
    in_battle: bool,
    log,
    log_pos: int,
    cap: int,
) -> int:
    """
    Cancel ONE single attack on `target_cell` by sacrificing `medic_cell`
    (or the terminal Medic in a `U <- M1 <- M2` chain per NH 3.0 p. 12).
    """
    cancel = _single_attack_cancel_amount(
        cells, pending, target_cell, rnd,
        is_netted, buff_melee, buff_ranged, buff_init, extra_act, in_battle,
    )
    cur_pd = int(pending[target_cell])
    if cancel > cur_pd:
        cancel = cur_pd
    sac_cell = _resolve_medic_chain_victim(cells, pending, is_netted, mod_owner, medic_cell)
    owner = int(cells[sac_cell, defs.COL_OWNER])
    rem = cur_pd - cancel
    pending[target_cell] = rem
    if rem <= 0:
        fl = (int(cells[target_cell, defs.COL_FLAGS]) & 0xFF) | defs.CFLAG_MEDIC_SAVED
        cells[target_cell, defs.COL_FLAGS] = _u8_to_i8(fl)
    pending[sac_cell] = 0
    for k in range(defs.CELL_BYTES):
        cells[sac_cell, k] = 0
    if log_pos < cap:
        log[log_pos, 0] = defs.EV_MEDIC
        log[log_pos, 1] = rnd
        log[log_pos, 2] = sac_cell
        log[log_pos, 3] = owner
        log[log_pos, 4] = target_cell
        log[log_pos, 5] = cancel
        log_pos += 1
    return log_pos


@njit(cache=True, nogil=True)
def medic_protected_wounded(cells, pending_dmg, is_netted, mod_owner, medic_cell: int, out_targets) -> int:
    """
    Fill `out_targets` with CAT_UNIT / CAT_HQ / CAT_MODULE cells belonging to `mod_owner[medic_cell]`
    connected to `medic_cell` that have `pending_dmg[u] > 0` and were not already fully saved.
    Per NH 3.0 p. 12: if the Medic itself receives lethal damage simultaneously, it dies & cannot heal.
    """
    t = cells[medic_cell, defs.COL_TYPE]
    if t == defs.T_NONE or HAS_MEDIC[t] == 0 or is_netted[medic_cell] != 0:
        return 0
    if int(cells[medic_cell, defs.COL_DMG]) + int(pending_dmg[medic_cell]) >= HP[t]:
        return 0
    rot = cells[medic_cell, defs.COL_ROT]
    eff_own = int(mod_owner[medic_cell])
    cnt = 0
    for d in range(defs.N_DIRS):
        if MOD_MEDIC_ROT[t, rot, d] == 0:
            continue
        nb = board.NEIGHBORS[medic_cell, d]
        if nb < 0 or cells[nb, defs.COL_OWNER] != eff_own:
            continue
        nb_cat = CATEGORY[cells[nb, defs.COL_TYPE]]
        if nb_cat != CAT_UNIT and nb_cat != CAT_HQ and nb_cat != CAT_MODULE:
            continue
        if pending_dmg[nb] > 0 and ((int(cells[nb, defs.COL_FLAGS]) & 0xFF) & defs.CFLAG_MEDIC_SAVED) == 0:
            out_targets[cnt] = nb
            cnt += 1
    return cnt


@njit(cache=True, nogil=True)
def find_usable_medics(cells, pending_dmg, is_netted, mod_owner, player: int, out_medics) -> int:
    """Return count of active Medics controlled by `player` (incl. Scoper-hijacked!) that can save >=1 ally."""
    tmp = np.empty(defs.N_DIRS, dtype=np.int8)
    cnt = 0
    for c in range(defs.N_CELLS):
        if int(mod_owner[c]) != player:
            continue
        if medic_protected_wounded(cells, pending_dmg, is_netted, mod_owner, c, tmp) > 0:
            out_medics[cnt] = c
            cnt += 1
    return cnt


@njit(cache=True, nogil=True)
def find_clown_candidate(cells, is_netted, buff_init, extra_act, player: int, rnd: int, bflags: int) -> int:
    """Return cell of `player`'s active non-netted Clown acting at `rnd` if not yet decided this rnd."""
    done_bit = defs.BFLAG_CLOWN_P1_DONE if player == defs.OWNER_P1 else defs.BFLAG_CLOWN_P2_DONE
    if (bflags & done_bit) != 0:
        return -1
    for c in range(defs.N_CELLS):
        if cells[c, defs.COL_OWNER] != player or is_netted[c] != 0:
            continue
        t = cells[c, defs.COL_TYPE]
        if IS_CLOWN[t] == 0:
            continue
        flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
        if pending_attack_slot(t, int(buff_init[c]), int(extra_act[c]), flags, rnd) >= 0:
            return c
    return -1


@njit(cache=True, nogil=True)
def find_qm_candidate(cells, is_netted, buff_init, extra_act, has_qm, player: int, rnd: int) -> int:
    """
    Return cell index of `player`'s first non-netted CAT_UNIT / CAT_HQ connected to Quartermaster
    that acts at `rnd`, has not used QM in this battle, and has not already chosen/skipped QM in `rnd`.
    """
    for c in range(defs.N_CELLS):
        if cells[c, defs.COL_OWNER] != player or is_netted[c] != 0 or has_qm[c] == 0:
            continue
        flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
        if (flags & defs.CFLAG_QM_DONE) != 0:
            continue
        if (flags & defs.CFLAG_QM_DIR_MASK) != 0:
            continue
        t = cells[c, defs.COL_TYPE]
        cat = CATEGORY[t]
        if cat != CAT_UNIT and cat != CAT_HQ:
            continue
        if pending_attack_slot(t, int(buff_init[c]), int(extra_act[c]), flags, rnd) < 0:
            continue
        if HAS_MELEE[t] or HAS_RANGED[t]:
            return c
    return -1


# --------------------------------------------------------------------------- #
# Resumable Battle & Non-Battle (Bomb / Sniper / Grenade) Medic State Machines
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _cells_view(state):
    return state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)


@njit(cache=True, nogil=True)
def _pending_view(state):
    return state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN]


@njit(cache=True, nogil=True)
def resolve_nonbattle_medics_and_deaths(state, log, log_start: int) -> tuple[bool, int]:
    """
    Advance mandatory Medic resolution (P1 -> P2) and apply pending damage/deaths
    for Instant Action tokens (Bomb / Sniper / Grenade) when `META_BATTLE_INIT == -1`.
    Returns `(finished, log_end)`.
    """
    cells = _cells_view(state)
    pending = _pending_view(state)
    cap = log.shape[0]
    log_pos = log_start

    is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
    bm = np.empty(defs.N_CELLS, dtype=np.int8)
    br = np.empty(defs.N_CELLS, dtype=np.int8)
    bi = np.empty(defs.N_CELLS, dtype=np.int8)
    ht = np.empty(defs.N_CELLS, dtype=np.int8)
    hm = np.empty(defs.N_CELLS, dtype=np.int8)
    hq = np.empty(defs.N_CELLS, dtype=np.int8)
    ea = np.empty(defs.N_CELLS, dtype=np.int8)
    mo = np.empty(defs.N_CELLS, dtype=np.int8)
    hr = np.empty(3, dtype=np.int8)
    medics_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    tgts_buf = np.empty(defs.N_DIRS, dtype=np.int8)

    compute_board_modifiers(cells, is_netted, bm, br, bi, ht, hm, hq, ea, mo, hr)
    sub = int(state[defs.META_BATTLE_SUBPHASE])

    if sub == defs.BSUB_MEDIC_P1:
        while True:
            n_med = find_usable_medics(cells, pending, is_netted, mo, defs.OWNER_P1, medics_buf)
            if n_med == 0:
                break
            if n_med == 1:
                mc = int(medics_buf[0])
                nt = medic_protected_wounded(cells, pending, is_netted, mo, mc, tgts_buf)
                if nt == 1:
                    log_pos = apply_medic_save(
                        cells, pending, mc, int(tgts_buf[0]), 0,
                        is_netted, bm, br, bi, ea, mo, False, log, log_pos, cap,
                    )
                    continue
                state[defs.META_PLAYER] = defs.OWNER_P1
                state[defs.META_STAGE] = defs.STAGE_MEDIC_TARGET
                state[defs.META_SRC_CELL] = mc
                state[defs.META_AUX_CELL] = defs.ACT_NONE
                return False, log_pos
            state[defs.META_PLAYER] = defs.OWNER_P1
            state[defs.META_STAGE] = defs.STAGE_MEDIC_PICK
            state[defs.META_SRC_CELL] = defs.ACT_NONE
            state[defs.META_AUX_CELL] = defs.ACT_NONE
            return False, log_pos
        sub = defs.BSUB_MEDIC_P2
        state[defs.META_BATTLE_SUBPHASE] = sub

    if sub == defs.BSUB_MEDIC_P2:
        while True:
            n_med = find_usable_medics(cells, pending, is_netted, mo, defs.OWNER_P2, medics_buf)
            if n_med == 0:
                break
            if n_med == 1:
                mc = int(medics_buf[0])
                nt = medic_protected_wounded(cells, pending, is_netted, mo, mc, tgts_buf)
                if nt == 1:
                    log_pos = apply_medic_save(
                        cells, pending, mc, int(tgts_buf[0]), 0,
                        is_netted, bm, br, bi, ea, mo, False, log, log_pos, cap,
                    )
                    continue
                state[defs.META_PLAYER] = defs.OWNER_P2
                state[defs.META_STAGE] = defs.STAGE_MEDIC_TARGET
                state[defs.META_SRC_CELL] = mc
                state[defs.META_AUX_CELL] = defs.ACT_NONE
                return False, log_pos
            state[defs.META_PLAYER] = defs.OWNER_P2
            state[defs.META_STAGE] = defs.STAGE_MEDIC_PICK
            state[defs.META_SRC_CELL] = defs.ACT_NONE
            state[defs.META_AUX_CELL] = defs.ACT_NONE
            return False, log_pos
        sub = defs.BSUB_DEATH
        state[defs.META_BATTLE_SUBPHASE] = sub

    log_pos = apply_pending_and_deaths(cells, pending, 0, log, log_pos, cap)
    state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_IDLE
    return True, log_pos


@njit(cache=True, nogil=True)
def start_battle(state, reason: int, log, log_start: int) -> tuple[bool, int]:
    """
    Initialize a new resumable battle on `state` and run until completion or
    until a player decision (Clown / Quartermaster / Medic) is required.
    """
    cells = _cells_view(state)
    pending = _pending_view(state)

    for c in range(defs.N_CELLS):
        pending[c] = 0
        cells[c, defs.COL_FLAGS] = 0

    is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_melee = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_ranged = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_init = np.empty(defs.N_CELLS, dtype=np.int8)
    has_transport = np.empty(defs.N_CELLS, dtype=np.int8)
    has_medic = np.empty(defs.N_CELLS, dtype=np.int8)
    has_qm = np.empty(defs.N_CELLS, dtype=np.int8)
    extra_act = np.empty(defs.N_CELLS, dtype=np.int8)
    mod_owner = np.empty(defs.N_CELLS, dtype=np.int8)
    has_recon = np.empty(3, dtype=np.int8)
    compute_board_modifiers(
        cells, is_netted, buff_melee, buff_ranged, buff_init,
        has_transport, has_medic, has_qm, extra_act, mod_owner, has_recon,
    )

    init_union = 0
    for c in range(defs.N_CELLS):
        t = cells[c, defs.COL_TYPE]
        if t != defs.T_NONE:
            init_union |= eff_init_mask(t, int(buff_init[c]), int(extra_act[c]))

    max_init = -1
    for lvl in range(defs.MAX_INITIATIVE, -1, -1):
        if (init_union >> lvl) & 1:
            max_init = lvl
            break

    if max_init < 0:
        return True, log_start

    state[defs.META_RETURN_PLAYER] = state[defs.META_PLAYER]
    state[defs.META_BATTLE_REASON] = reason
    state[defs.META_BATTLE_INIT] = max_init
    state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_CLOWN_P1
    state[defs.META_BATTLE_FLAGS] = 0
    return battle_resume(state, log, log_start)


@njit(cache=True, nogil=True)
def battle_resume(state, log, log_start: int) -> tuple[bool, int]:
    """
    Advance an active battle until either a player choice is needed
    (Clown / Quartermaster / Medic) or all initiative levels down to 0 complete.
    """
    cells = _cells_view(state)
    pending = _pending_view(state)
    cap = log.shape[0]
    log_pos = log_start

    is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_melee = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_ranged = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_init = np.empty(defs.N_CELLS, dtype=np.int8)
    has_transport = np.empty(defs.N_CELLS, dtype=np.int8)
    has_medic = np.empty(defs.N_CELLS, dtype=np.int8)
    has_qm = np.empty(defs.N_CELLS, dtype=np.int8)
    extra_act = np.empty(defs.N_CELLS, dtype=np.int8)
    mod_owner = np.empty(defs.N_CELLS, dtype=np.int8)
    has_recon = np.empty(3, dtype=np.int8)
    medics_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    tgts_buf = np.empty(defs.N_DIRS, dtype=np.int8)

    while state[defs.META_BATTLE_INIT] >= 0:
        rnd = int(state[defs.META_BATTLE_INIT])
        sub = int(state[defs.META_BATTLE_SUBPHASE])

        compute_board_modifiers(
            cells, is_netted, buff_melee, buff_ranged, buff_init,
            has_transport, has_medic, has_qm, extra_act, mod_owner, has_recon,
        )

        # Skip empty initiative levels quickly
        if sub == defs.BSUB_CLOWN_P1:
            any_actor = False
            for c in range(defs.N_CELLS):
                t = cells[c, defs.COL_TYPE]
                if t != defs.T_NONE and is_netted[c] == 0:
                    fl = int(cells[c, defs.COL_FLAGS]) & 0xFF
                    if pending_attack_slot(t, int(buff_init[c]), int(extra_act[c]), fl, rnd) >= 0:
                        any_actor = True
                        break
            if not any_actor:
                if rnd == 0:
                    break
                state[defs.META_BATTLE_INIT] = rnd - 1
                state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_CLOWN_P1
                state[defs.META_BATTLE_FLAGS] = 0
                continue

        # 0a. Clown P1
        if sub == defs.BSUB_CLOWN_P1:
            cc = find_clown_candidate(cells, is_netted, buff_init, extra_act, defs.OWNER_P1, rnd, int(state[defs.META_BATTLE_FLAGS]))
            if cc >= 0:
                state[defs.META_PLAYER] = defs.OWNER_P1
                state[defs.META_STAGE] = defs.STAGE_CLOWN_CHOICE
                state[defs.META_AUX_CELL] = cc
                state[defs.META_SRC_CELL] = defs.ACT_NONE
                return False, log_pos
            sub = defs.BSUB_CLOWN_P2
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 0b. Clown P2
        if sub == defs.BSUB_CLOWN_P2:
            cc = find_clown_candidate(cells, is_netted, buff_init, extra_act, defs.OWNER_P2, rnd, int(state[defs.META_BATTLE_FLAGS]))
            if cc >= 0:
                state[defs.META_PLAYER] = defs.OWNER_P2
                state[defs.META_STAGE] = defs.STAGE_CLOWN_CHOICE
                state[defs.META_AUX_CELL] = cc
                state[defs.META_SRC_CELL] = defs.ACT_NONE
                return False, log_pos
            sub = defs.BSUB_QM_P1
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 1a. Quartermaster P1
        if sub == defs.BSUB_QM_P1:
            qc = find_qm_candidate(cells, is_netted, buff_init, extra_act, has_qm, defs.OWNER_P1, rnd)
            if qc >= 0:
                state[defs.META_PLAYER] = defs.OWNER_P1
                state[defs.META_STAGE] = defs.STAGE_QM_CHOICE
                state[defs.META_AUX_CELL] = qc
                state[defs.META_SRC_CELL] = defs.ACT_NONE
                return False, log_pos
            sub = defs.BSUB_QM_P2
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 1b. Quartermaster P2
        if sub == defs.BSUB_QM_P2:
            qc = find_qm_candidate(cells, is_netted, buff_init, extra_act, has_qm, defs.OWNER_P2, rnd)
            if qc >= 0:
                state[defs.META_PLAYER] = defs.OWNER_P2
                state[defs.META_STAGE] = defs.STAGE_QM_CHOICE
                state[defs.META_AUX_CELL] = qc
                state[defs.META_SRC_CELL] = defs.ACT_NONE
                return False, log_pos
            sub = defs.BSUB_HITS
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 2. Compute simultaneous hits at level `rnd` into `pending`
        if sub == defs.BSUB_HITS:
            log_pos = _compute_level_hits(
                cells, rnd, is_netted, buff_melee, buff_ranged, buff_init, extra_act,
                pending, log, log_pos, cap,
            )
            sub = defs.BSUB_MEDIC_P1
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 3a. Mandatory Medic P1 (auto-applies when unique Medic + unique wounded target!)
        if sub == defs.BSUB_MEDIC_P1:
            while True:
                n_med = find_usable_medics(cells, pending, is_netted, mod_owner, defs.OWNER_P1, medics_buf)
                if n_med == 0:
                    break
                if n_med == 1:
                    mc = int(medics_buf[0])
                    nt = medic_protected_wounded(cells, pending, is_netted, mod_owner, mc, tgts_buf)
                    if nt == 1:
                        log_pos = apply_medic_save(
                            cells, pending, mc, int(tgts_buf[0]), rnd,
                            is_netted, buff_melee, buff_ranged, buff_init, extra_act, mod_owner,
                            True, log, log_pos, cap,
                        )
                        continue
                    state[defs.META_PLAYER] = defs.OWNER_P1
                    state[defs.META_STAGE] = defs.STAGE_MEDIC_TARGET
                    state[defs.META_SRC_CELL] = mc
                    state[defs.META_AUX_CELL] = defs.ACT_NONE
                    return False, log_pos
                state[defs.META_PLAYER] = defs.OWNER_P1
                state[defs.META_STAGE] = defs.STAGE_MEDIC_PICK
                state[defs.META_SRC_CELL] = defs.ACT_NONE
                state[defs.META_AUX_CELL] = defs.ACT_NONE
                return False, log_pos
            sub = defs.BSUB_MEDIC_P2
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 3b. Mandatory Medic P2 (auto-applies when unique Medic + unique wounded target!)
        if sub == defs.BSUB_MEDIC_P2:
            while True:
                n_med = find_usable_medics(cells, pending, is_netted, mod_owner, defs.OWNER_P2, medics_buf)
                if n_med == 0:
                    break
                if n_med == 1:
                    mc = int(medics_buf[0])
                    nt = medic_protected_wounded(cells, pending, is_netted, mod_owner, mc, tgts_buf)
                    if nt == 1:
                        log_pos = apply_medic_save(
                            cells, pending, mc, int(tgts_buf[0]), rnd,
                            is_netted, buff_melee, buff_ranged, buff_init, extra_act, mod_owner,
                            True, log, log_pos, cap,
                        )
                        continue
                    state[defs.META_PLAYER] = defs.OWNER_P2
                    state[defs.META_STAGE] = defs.STAGE_MEDIC_TARGET
                    state[defs.META_SRC_CELL] = mc
                    state[defs.META_AUX_CELL] = defs.ACT_NONE
                    return False, log_pos
                state[defs.META_PLAYER] = defs.OWNER_P2
                state[defs.META_STAGE] = defs.STAGE_MEDIC_PICK
                state[defs.META_SRC_CELL] = defs.ACT_NONE
                state[defs.META_AUX_CELL] = defs.ACT_NONE
                return False, log_pos
            sub = defs.BSUB_DEATH
            state[defs.META_BATTLE_SUBPHASE] = sub

        # 4. Finalize attack-slot masks, clear per-phase QM/Clown flags, apply damage & remove dead tiles
        _mark_level_acted_and_clear_qm(cells, rnd, is_netted, buff_init, extra_act)
        log_pos = apply_pending_and_deaths(cells, pending, rnd, log, log_pos, cap)

        if rnd == 0:
            break
        state[defs.META_BATTLE_INIT] = rnd - 1
        state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_CLOWN_P1
        state[defs.META_BATTLE_FLAGS] = 0

    # Battle finished! Clean battle fields and restore turn owner.
    for c in range(defs.N_CELLS):
        pending[c] = 0
        cells[c, defs.COL_FLAGS] = 0

    state[defs.META_BATTLE_INIT] = -1
    state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_IDLE
    state[defs.META_BATTLE_FLAGS] = 0
    state[defs.META_SRC_CELL] = defs.ACT_NONE
    state[defs.META_AUX_CELL] = defs.ACT_NONE
    state[defs.META_PLAYER] = state[defs.META_RETURN_PLAYER]
    return True, log_pos


# --------------------------------------------------------------------------- #
# Fast non-pausing battle simulation (for HeuristicBot / SearchBot eval_state)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def fast_battle(cells, alive_buffer, log, log_start=0):
    """
    Atomic battle simulation in place on `cells` (`int8[19, CELL_BYTES]`):
    includes all 4-army mechanics (nets, Scoper, Saboteur, Mother, Gauss, greedy Clown, mandatory Medic).
    """
    cap = log.shape[0]
    log_pos = log_start

    pending = np.zeros(defs.N_CELLS, dtype=np.int8)
    is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_melee = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_ranged = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_init = np.empty(defs.N_CELLS, dtype=np.int8)
    has_transport = np.empty(defs.N_CELLS, dtype=np.int8)
    has_medic = np.empty(defs.N_CELLS, dtype=np.int8)
    has_qm = np.empty(defs.N_CELLS, dtype=np.int8)
    extra_act = np.empty(defs.N_CELLS, dtype=np.int8)
    mod_owner = np.empty(defs.N_CELLS, dtype=np.int8)
    has_recon = np.empty(3, dtype=np.int8)
    targets_buf = np.empty(defs.N_DIRS, dtype=np.int8)

    for c in range(defs.N_CELLS):
        cells[c, defs.COL_FLAGS] = 0

    for rnd in range(defs.MAX_INITIATIVE, -1, -1):
        compute_board_modifiers(
            cells, is_netted, buff_melee, buff_ranged, buff_init,
            has_transport, has_medic, has_qm, extra_act, mod_owner, has_recon,
        )

        any_actor = False
        for c in range(defs.N_CELLS):
            t = cells[c, defs.COL_TYPE]
            if t != defs.T_NONE and is_netted[c] == 0:
                fl = int(cells[c, defs.COL_FLAGS]) & 0xFF
                if pending_attack_slot(t, int(buff_init[c]), int(extra_act[c]), fl, rnd) >= 0:
                    any_actor = True
                    # Simple greedy heuristic for Moloch Clown explosion in fast_battle
                    if IS_CLOWN[t] != 0:
                        own = int(cells[c, defs.COL_OWNER])
                        blast_val = -2
                        for d in range(defs.N_DIRS):
                            nb = board.NEIGHBORS[c, d]
                            if nb < 0 or cells[nb, defs.COL_TYPE] == defs.T_NONE:
                                continue
                            w = 4 if CATEGORY[cells[nb, defs.COL_TYPE]] == CAT_HQ else 2
                            if int(cells[nb, defs.COL_OWNER]) == own:
                                blast_val -= w
                            else:
                                blast_val += w
                        if blast_val > 1:
                            fl = (fl & ~defs.CFLAG_QM_DIR_MASK) | (defs.CFLAG_CLOWN_EXPLODE_RAW << defs.CFLAG_QM_DIR_SHIFT)
                            cells[c, defs.COL_FLAGS] = _u8_to_i8(fl)
        if not any_actor:
            continue

        log_pos = _compute_level_hits(
            cells, rnd, is_netted, buff_melee, buff_ranged, buff_init, extra_act,
            pending, log, log_pos, cap,
        )

        # Mandatory auto-Medic: loop until no usable Medic remains (supports multi-Medic & chains!)
        while True:
            saved_any = False
            for m in range(defs.N_CELLS):
                n_t = medic_protected_wounded(cells, pending, is_netted, mod_owner, m, targets_buf)
                if n_t == 0:
                    continue
                save_u = int(targets_buf[0])
                best_score = -1
                for k in range(n_t):
                    u = int(targets_buf[k])
                    lethal = 100 if (cells[u, defs.COL_DMG] + pending[u] >= HP[cells[u, defs.COL_TYPE]]) else 0
                    sc = lethal + int(pending[u])
                    if sc > best_score:
                        best_score = sc
                        save_u = u
                log_pos = apply_medic_save(
                    cells, pending, m, save_u, rnd,
                    is_netted, buff_melee, buff_ranged, buff_init, extra_act, mod_owner,
                    True, log, log_pos, cap,
                )
                saved_any = True
                break
            if not saved_any:
                break

        _mark_level_acted_and_clear_qm(cells, rnd, is_netted, buff_init, extra_act)
        log_pos = apply_pending_and_deaths(cells, pending, rnd, log, log_pos, cap)

    for c in range(defs.N_CELLS):
        cells[c, defs.COL_FLAGS] = 0

    p1 = 0
    p2 = 0
    for c in range(defs.N_CELLS):
        o = cells[c, defs.COL_OWNER]
        if o == defs.OWNER_P1:
            p1 += 1
        elif o == defs.OWNER_P2:
            p2 += 1
    return (p1 - p2) / defs.N_CELLS, log_pos


# Alias for legacy callers
battle = fast_battle
