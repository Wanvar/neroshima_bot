import numpy as np

from src.nhex import board, defs
from src.nhex.engine import battle
from src.nhex.tiles import HP, ROT_PERIOD, TILE_ID


def _run_battle(cells):
    alive = np.zeros(defs.N_CELLS, dtype=np.int8)
    log = np.zeros((defs.LOG_CAP, defs.LOG_COLS), dtype=np.int16)
    score, log_count = battle.battle(cells, alive, log, 0)
    return score, log[:log_count]


def test_ranged_hits_first_enemy_over_empty_cells():
    # Straight ray along dir 3 from cell 0: [4, 9, 14, 18]
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # P1 marksman (init 3, ranged dir 3, 1 dmg) at cell 0
    cells[0] = [TILE_ID["marksman"], defs.OWNER_P1, 3, 0]
    # P2 tough_one (init 1, hp 2, facing away dir 3) at cell 14 (dist 3)
    cells[14] = [TILE_ID["tough_one"], defs.OWNER_P2, 3, 0]
    # P2 warrior at cell 18 (dist 4, behind cell 14) -> must NOT be hit!
    cells[18] = [TILE_ID["warrior"], defs.OWNER_P2, 3, 0]

    _, log = _run_battle(cells)
    # Cell 14 took 1 dmg (survived with 2 HP), cell 18 untouched
    assert cells[14, defs.COL_TYPE] == TILE_ID["tough_one"]
    assert cells[14, defs.COL_DMG] == 1
    assert cells[18, defs.COL_TYPE] == TILE_ID["warrior"]
    assert cells[18, defs.COL_DMG] == 0
    assert np.any((log[:, 0] == defs.EV_HIT_RANGED) & (log[:, 2] == 0) & (log[:, 4] == 14))


def test_ranged_blocked_by_friendly_unit():
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # P1 marksman at cell 0 shooting dir 3 -> ray [4, 9, 14, 18]
    cells[0] = [TILE_ID["marksman"], defs.OWNER_P1, 3, 0]
    # Friendly P1 tough_one at cell 4 blocks line of sight!
    cells[4] = [TILE_ID["tough_one"], defs.OWNER_P1, 0, 0]
    # Enemy P2 assassin at cell 9 (behind friendly) -> safe!
    cells[9] = [TILE_ID["assassin"], defs.OWNER_P2, 3, 0]

    _, log = _run_battle(cells)
    assert cells[4, defs.COL_DMG] == 0
    assert cells[9, defs.COL_TYPE] == TILE_ID["assassin"]
    assert cells[9, defs.COL_DMG] == 0
    assert not np.any(log[:, 0] == defs.EV_HIT_RANGED)


def test_ranged_line_of_sight_opens_after_higher_init_kill():
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # Ray from 0 along dir 3: [4, 9, 14, 18]
    # P1 gunner (init 2, ranged dir 3 -> rot 3 puts [1,1] on dirs 3,4) at cell 0
    cells[0] = [TILE_ID["gunner"], defs.OWNER_P1, 3, 0]
    # P2 assassin (init 3, hp 1) at cell 4 — blocks cell 9 initially, faces away
    cells[4] = [TILE_ID["assassin"], defs.OWNER_P2, 3, 0]
    # P1 assassin (init 3) at cell 1 attacks cell 4 (neighbor[1, 2] == 4) -> kills blocker at init 3!
    assert board.NEIGHBORS[1, 2] == 4
    cells[1] = [TILE_ID["assassin"], defs.OWNER_P1, 2, 0]
    # P2 warrior (init 2, hp 1) at cell 9 -> now exposed at init 2!
    cells[9] = [TILE_ID["warrior"], defs.OWNER_P2, 3, 0]

    _, log = _run_battle(cells)
    assert cells[4, defs.COL_TYPE] == defs.T_NONE
    assert cells[9, defs.COL_TYPE] == defs.T_NONE
    assert np.any((log[:, 0] == defs.EV_HIT_RANGED) & (log[:, 1] == 2) & (log[:, 4] == 9))


def test_ranged_simultaneous_same_init_does_not_shoot_through():
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # Two P1 marksmen (both init 3) shooting dir 3 along [4, 9, 14, 18]:
    # Cell 0 shoots dir 3 -> blocked by friendly at cell 4 (wait, put second marksman off-ray!)
    # Cell 0: P1 marksman shooting dir 3 -> ray [4, 9, 14, 18]
    cells[0] = [TILE_ID["marksman"], defs.OWNER_P1, 3, 0]
    # Cell 1: P1 assassin (init 3) melee hitting cell 4 (dir 2)
    cells[1] = [TILE_ID["assassin"], defs.OWNER_P1, 2, 0]
    # Cell 4: P2 warrior (init 2, hp 1) — dies in death phase of init 3, STILL blocks marksman at init 3!
    cells[4] = [TILE_ID["warrior"], defs.OWNER_P2, 3, 0]
    # Cell 9: P2 warrior (init 2, hp 1) — shielded during init 3!
    cells[9] = [TILE_ID["warrior"], defs.OWNER_P2, 3, 0]

    _run_battle(cells)
    assert cells[4, defs.COL_TYPE] == defs.T_NONE
    # Cell 9 survived because cell 4 was still alive during init 3 hit phase
    assert cells[9, defs.COL_TYPE] == TILE_ID["warrior"]
    assert cells[9, defs.COL_DMG] == 0


def test_piercing_hits_all_enemies_and_ignores_friendlies():
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # Ray from cell 0 along dir 3: [4, 9, 14, 18]
    # P1 railgun (init 1, piercing 2 dmg on dir 3) at cell 0
    cells[0] = [TILE_ID["railgun"], defs.OWNER_P1, 3, 0]
    # Cell 4: friendly P1 tough_one (hp 2) -> must take 0 dmg and NOT block!
    cells[4] = [TILE_ID["tough_one"], defs.OWNER_P1, 3, 0]
    # Cell 9: enemy P2 gladiator (hp 2) -> takes 2 piercing dmg -> dies!
    cells[9] = [TILE_ID["gladiator"], defs.OWNER_P2, 3, 0]
    # Cell 14: enemy P2 HQ (hp 20) -> takes 2 piercing dmg!
    cells[14] = [TILE_ID["hq"], defs.OWNER_P2, 0, 0]
    # Cell 18: enemy P2 tough_one (hp 2) -> takes 2 piercing dmg -> dies!
    cells[18] = [TILE_ID["tough_one"], defs.OWNER_P2, 3, 0]

    _, log = _run_battle(cells)
    assert cells[4, defs.COL_TYPE] == TILE_ID["tough_one"]
    assert cells[4, defs.COL_DMG] == 0
    assert cells[9, defs.COL_TYPE] == defs.T_NONE
    assert cells[14, defs.COL_TYPE] == TILE_ID["hq"]
    assert cells[14, defs.COL_DMG] == 2
    assert cells[18, defs.COL_TYPE] == defs.T_NONE

    pierce_hits = log[log[:, 0] == defs.EV_HIT_PIERCING]
    assert set(pierce_hits[:, 4].tolist()) == {9, 14, 18}


def test_gauss_bidirectional_piercing_and_rot_period():
    assert ROT_PERIOD[TILE_ID["gauss"]] == 3
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # P1 gauss at center cell 9, rot 0 -> piercing dir 0 ([4, 0]) and dir 3 ([14, 18])
    cells[9] = [TILE_ID["gauss"], defs.OWNER_P1, 0, 0]
    cells[0] = [TILE_ID["warrior"], defs.OWNER_P2, 0, 0]
    cells[4] = [TILE_ID["warrior"], defs.OWNER_P2, 0, 0]
    cells[14] = [TILE_ID["warrior"], defs.OWNER_P2, 3, 0]
    cells[18] = [TILE_ID["warrior"], defs.OWNER_P2, 3, 0]

    _run_battle(cells)
    for c in (0, 4, 14, 18):
        assert cells[c, defs.COL_TYPE] == defs.T_NONE
    assert cells[9, defs.COL_TYPE] == TILE_ID["gauss"]


def test_heavy_gunner_hybrid_melee_and_ranged():
    cells = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # P1 heavy_gunner at cell 9, rot 0:
    #   init [1, 2], melee dir 0 (cell 4), ranged dir 2 ([12, 15]) and dir 4 ([11, 13])
    cells[9] = [TILE_ID["heavy_gunner"], defs.OWNER_P1, 0, 0]
    cells[4] = [TILE_ID["tough_one"], defs.OWNER_P2, 0, 0]   # hit twice by melee (init 2 & 1) -> dies
    cells[15] = [TILE_ID["tough_one"], defs.OWNER_P2, 3, 0]  # dist 2 dir 2: hit twice by ranged -> dies
    cells[13] = [TILE_ID["tough_one"], defs.OWNER_P2, 3, 0]  # dist 2 dir 4: hit twice by ranged -> dies

    _, log = _run_battle(cells)
    assert cells[4, defs.COL_TYPE] == defs.T_NONE
    assert cells[15, defs.COL_TYPE] == defs.T_NONE
    assert cells[13, defs.COL_TYPE] == defs.T_NONE
    assert np.any(log[:, 0] == defs.EV_HIT)
    assert np.any(log[:, 0] == defs.EV_HIT_RANGED)


def run_tests():
    test_ranged_hits_first_enemy_over_empty_cells()
    test_ranged_blocked_by_friendly_unit()
    test_ranged_line_of_sight_opens_after_higher_init_kill()
    test_ranged_simultaneous_same_init_does_not_shoot_through()
    test_piercing_hits_all_enemies_and_ignores_friendlies()
    test_gauss_bidirectional_piercing_and_rot_period()
    test_heavy_gunner_hybrid_melee_and_ranged()
    print("success for test_battle_ranged_piercing.py")


if __name__ == "__main__":
    run_tests()
