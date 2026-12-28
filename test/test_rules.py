import numpy as np

from src.nhex import defs
from src.nhex.engine import rules, state as est
from src.nhex.game import (
    Game,
    IllegalMove,
    discard_action,
    end_action,
    place_action,
    token_action,
)
from src.nhex.tiles import DECK_COUNT, HP, T_BATTLE, T_HQ, TILE_ID


def _make_scratch():
    alive = np.zeros(defs.N_CELLS, dtype=np.int8)
    prebattle = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    log = np.zeros((defs.LOG_CAP, defs.LOG_COLS), dtype=np.int16)
    return alive, prebattle, log


def _place_both_hqs(g: Game, cell1: int = 0, cell2: int = 18):
    assert g.phase == defs.PHASE_SETUP
    p1 = g.current_player
    p2 = 3 - p1

    # Cannot pass while holding HQ
    assert g.check_action(end_action()) == rules.ERRORS[rules.ERR_CANNOT_PASS_HQ]
    acts = g.legal_actions()
    assert len(acts) == defs.N_CELLS
    assert np.all(acts[:, defs.ACT_KIND] == defs.ACT_PLACE)

    g.step(place_action(0, cell1, 0))
    assert g.turn == 1
    assert g.phase == defs.PHASE_SETUP
    assert g.current_player == p2
    assert g.hand_names(p2) == ["hq"]
    assert g.check_action(end_action()) == rules.ERRORS[rules.ERR_CANNOT_PASS_HQ]

    acts = g.legal_actions()
    assert len(acts) == defs.N_CELLS - 1

    g.step(place_action(0, cell2, 0))
    assert g.turn == 2
    assert g.phase == defs.PHASE_PLAY
    assert g.current_player == p1
    return p1, p2


def test_setup_and_draw_schedule():
    g = Game(seed=42)
    p1, p2 = _place_both_hqs(g)

    # Turn 2: first player draws 1 tile, no discard required, can pass
    assert len(g.hand(p1)) == 1
    assert g.stage == defs.STAGE_PLACE
    assert g.check_action(end_action()) is None
    g.step(end_action())

    # Turn 3: second player draws 2 tiles, no discard required, can pass
    assert g.turn == 3
    assert g.current_player == p2
    assert len(g.hand(p2)) == 2
    assert g.stage == defs.STAGE_PLACE
    assert g.check_action(end_action()) is None
    g.step(end_action())

    # Turn 4: first player kept 1 tile, draws 2 -> 3 tiles -> MUST discard
    assert g.turn == 4
    assert g.current_player == p1
    assert len(g.hand(p1)) == 3
    assert g.stage == defs.STAGE_DISCARD
    assert g.check_action(end_action()) == rules.ERRORS[rules.ERR_WRONG_STAGE]
    acts = g.legal_actions()
    assert len(acts) >= 1
    assert np.all(acts[:, defs.ACT_KIND] == defs.ACT_DISCARD)

    # Discard index 1 -> hand shrinks to 2, enters STAGE_PLACE, now can pass
    kept = [int(g.hand(p1)[0]), int(g.hand(p1)[2])]
    g.step(discard_action(1))
    assert g.current_player == p1
    assert g.stage == defs.STAGE_PLACE
    assert g.hand(p1).tolist() == kept
    assert g.check_action(end_action()) is None
    g.step(end_action())

    # Turn 5: second player kept 2 tiles, draws 1 -> 3 tiles -> MUST discard
    assert g.turn == 5
    assert g.current_player == p2
    assert len(g.hand(p2)) == 3
    assert g.stage == defs.STAGE_DISCARD


def test_auto_pass_when_hand_empties():
    g = Game(seed=7)
    p1, p2 = _place_both_hqs(g, cell1=0, cell2=18)

    # Force a unit in p1's 1-tile hand on turn 2
    p1_idx = p1 - 1
    pile_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    ptr = int(g.state[defs.PILE_PTR_OFF + p1_idx])
    g.state[pile_off + ptr] = TILE_ID["warrior"]

    # Playing the only tile in hand auto-ends turn -> switches to p2
    g.step(place_action(0, 9, 0))
    assert g.current_player == p2
    assert g.turn == 3
    assert len(g.hand(p1)) == 0
    assert len(g.hand(p2)) == 2


def test_final_phase_rules_and_final_battle():
    g = Game(seed=99)
    p1, p2 = _place_both_hqs(g, cell1=4, cell2=9)

    # Place a p1 assassin at cell 7 attacking p2's HQ at cell 9 (dir 4: neighbor[7, 4] == 9)
    g.cells[7] = [TILE_ID["assassin"], p1, 4, 0]

    # Set up turn 4 so p1 is about to finish their turn and p2 will draw their LAST 2 tiles
    g.state[defs.META_TURN] = 4
    g.state[defs.META_PLAYER] = p1
    g.state[defs.META_STAGE] = defs.STAGE_PLACE
    g.state[defs.META_PLACEMENTS_LEFT] = 2

    p1_idx = p1 - 1
    p2_idx = p2 - 1
    # p1 has 1 tile in hand and plenty in deck
    g.state[defs.PILE_PTR_OFF + p1_idx] = 5
    g.state[defs.HAND_LEN_OFF + p1_idx] = 1

    # p2 has 0 tiles in hand and only 2 tiles left in deck (warrior + battle) -> NO discard!
    p2_off = defs.PILES_OFF + p2_idx * defs.PILE_LEN
    g.state[defs.PILE_PTR_OFF + p2_idx] = defs.PILE_LEN - 2
    g.state[defs.HAND_LEN_OFF + p2_idx] = 0
    g.state[p2_off + defs.PILE_LEN - 2] = T_BATTLE
    g.state[p2_off + defs.PILE_LEN - 1] = TILE_ID["warrior"]

    # p1 ends turn -> p2 draws last 2 tiles -> PHASE_FINAL begins with final_left = 2
    g.step(end_action())
    assert g.current_player == p2
    assert g.phase == defs.PHASE_FINAL
    assert g.final_left == 2
    assert len(g.hand(p2)) == 2
    assert g.deck_left(p2) == 0
    assert g.stage == defs.STAGE_PLACE  # only 2 tiles, so no mandatory discard

    # Manual battle token must be forbidden in PHASE_FINAL
    assert g.check_action(token_action(0)) == rules.ERRORS[rules.ERR_NO_BATTLE_IN_FINAL]
    acts = g.legal_actions()
    assert not np.any(acts[:, defs.ACT_KIND] == defs.ACT_TOKEN)

    # p2 passes -> final_left drops to 1 -> p1 gets their last turn
    g.step(end_action())
    assert not g.done
    assert g.current_player == p1
    assert g.phase == defs.PHASE_FINAL
    assert g.final_left == 1
    assert len(g.hand(p1)) == 3
    assert g.stage == defs.STAGE_DISCARD

    # Even if p1 holds a battle token in PHASE_FINAL, discarding it in STAGE_DISCARD is allowed
    p1_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    p1_ptr = int(g.state[defs.PILE_PTR_OFF + p1_idx])
    g.state[p1_off + p1_ptr] = T_BATTLE
    g.step(discard_action(0))
    assert g.stage == defs.STAGE_PLACE

    # p1 passes -> turn returns to p2 (who exhausted deck) -> Final Battle runs!
    g.step(end_action())
    assert g.done
    assert g.final_left == 0
    # In Final Battle: p1's assassin (init 3) hit p2 HQ for 1, then at init 0 HQs hit each other for 1.
    # So p1 HQ has 19 HP and p2 HQ has 18 HP -> p1 wins!
    assert g.hq_hp(p1) == 19
    assert g.hq_hp(p2) == 18
    assert g.winner == p1


def test_hq_death_ends_game_immediately():
    g = Game(seed=11)
    p1, p2 = _place_both_hqs(g, cell1=4, cell2=9)

    # Damage p2's HQ to 19 (1 HP left) and give p1 a battle token
    g.cells[9, defs.COL_DMG] = HP[T_HQ] - 1
    p1_idx = p1 - 1
    p1_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    p1_ptr = int(g.state[defs.PILE_PTR_OFF + p1_idx])
    g.state[p1_off + p1_ptr] = T_BATTLE

    # Playing battle token kills p2's HQ at init 0 (p1 HQ at cell 4 attacks cell 9)
    g.step(token_action(0))
    assert g.done
    assert g.winner == p1
    assert g.hq_hp(p2) == 0
    assert g.hq_hp(p1) == 19
    assert len(g.legal_actions()) == 0


def test_mutual_hq_death_is_draw():
    g = Game(seed=12)
    p1, p2 = _place_both_hqs(g, cell1=4, cell2=9)
    g.cells[4, defs.COL_DMG] = HP[T_HQ] - 1
    g.cells[9, defs.COL_DMG] = HP[T_HQ] - 1

    p1_idx = p1 - 1
    p1_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    p1_ptr = int(g.state[defs.PILE_PTR_OFF + p1_idx])
    g.state[p1_off + p1_ptr] = T_BATTLE

    g.step(token_action(0))
    assert g.done
    assert g.winner == defs.WINNER_DRAW
    assert g.hq_hp(p1) == 0
    assert g.hq_hp(p2) == 0


def test_board_full_triggers_immediate_battle():
    g = Game(seed=15)
    p1, p2 = _place_both_hqs(g, cell1=0, cell2=18)

    # Fill cells 1..17 with warriors; leave only cell 17 empty so placing fills board
    for c in range(1, 17):
        owner = p1 if c % 2 == 1 else p2
        g.cells[c] = [TILE_ID["warrior"], owner, 0, 0]

    p1_idx = p1 - 1
    p1_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    p1_ptr = int(g.state[defs.PILE_PTR_OFF + p1_idx])
    g.state[p1_off + p1_ptr] = TILE_ID["warrior"]

    g.step(place_action(0, 17, 0))
    # A battle must have run and logged hits/deaths
    assert g._log_count > 0
    assert "INIT" in g.battle_log()


def test_apply_action_does_not_mutate_parent():
    parent = np.zeros(defs.STATE_LEN, dtype=np.int8)
    child = np.zeros(defs.STATE_LEN, dtype=np.int8)
    est.new_game(parent, 123)
    parent_copy = parent.copy()

    alive, prebattle, log = _make_scratch()
    act = place_action(0, 9, 0)
    rules.apply_action(parent, act, child, alive, prebattle, log)

    np.testing.assert_array_equal(parent, parent_copy)
    assert child[defs.META_TURN] == 1
    assert child[defs.BOARD_OFF + 9 * defs.CELL_BYTES + defs.COL_TYPE] == T_HQ


def test_fuzz_random_games_and_invariants():
    expected_pile = np.asarray(DECK_COUNT, dtype=np.int64).copy()
    expected_pile[T_HQ] = 1

    for seed in range(1, 201):
        rng = np.random.default_rng(seed)
        g = Game(seed=seed)

        steps = 0
        while not g.done:
            steps += 1
            assert steps < 300, f"game {seed} did not terminate in 300 actions"

            acts = g.legal_actions()
            assert len(acts) > 0, f"no legal actions while not done (seed={seed})"

            # Every generated legal action must pass check_action
            if steps <= 10 or steps % 15 == 0:
                for k in range(len(acts)):
                    assert g.check_action(acts[k]) is None

            # Pile multiset invariant for both players
            for player in (defs.OWNER_P1, defs.OWNER_P2):
                p_idx = player - 1
                pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
                pile = g.state[pile_off: pile_off + defs.PILE_LEN].astype(np.int64)
                counts = np.bincount(pile, minlength=defs.N_TILE_TYPES)
                np.testing.assert_array_equal(counts, expected_pile)

            act = acts[int(rng.integers(len(acts)))].copy()
            g.step(act, validate=True)

        assert g.winner in (defs.OWNER_P1, defs.OWNER_P2, defs.WINNER_DRAW)
        assert len(g.legal_actions()) == 0
        try:
            g.step(end_action())
            raise AssertionError("expected IllegalMove after game done")
        except IllegalMove:
            pass


def run_tests():
    test_setup_and_draw_schedule()
    test_auto_pass_when_hand_empties()
    test_final_phase_rules_and_final_battle()
    test_hq_death_ends_game_immediately()
    test_mutual_hq_death_is_draw()
    test_board_full_triggers_immediate_battle()
    test_apply_action_does_not_mutate_parent()
    test_fuzz_random_games_and_invariants()
    print("success for test_rules.py")


if __name__ == "__main__":
    run_tests()
