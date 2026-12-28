import numpy as np

from src.nhex import defs
from src.nhex.bots import HeuristicBot, RandomBot, SearchBot, play_game, play_match
from src.nhex.engine import rules, state as est
from src.nhex.game import Game, place_action
from src.nhex.tiles import HP, T_BATTLE, T_HQ, TILE_ID


def test_bots_never_mutate_state_and_play_legally():
    bots = [RandomBot(), HeuristicBot(), SearchBot(depth=2, beam_width=8)]
    rng = np.random.default_rng(123)

    for bot in bots:
        g = Game(seed=42)
        for _ in range(25):
            if g.done:
                break
            snap = g.state.copy()
            act = bot.select_action(g.state, rng)
            np.testing.assert_array_equal(g.state, snap)
            assert rules.check_action(g.state, act) == rules.ERR_OK
            g.step(act, validate=True)


def test_search_bot_does_not_peek_undrawn_piles():
    """Shuffling both undrawn piles must NOT change SearchBot's action for a fixed rng seed."""
    g = Game(seed=99)
    rng = np.random.default_rng(99)
    for _ in range(10):
        g.step(g.random_action(rng))

    s1 = g.state.copy()
    s2 = g.state.copy()
    # Shuffle both players' undrawn piles differently in s2
    est.determinize_for(s2, defs.OWNER_P1, 77777)
    est.determinize_for(s2, defs.OWNER_P2, 88888)

    bot = SearchBot(depth=2, beam_width=8)
    a1 = bot.select_action(s1, np.random.default_rng(555))
    a2 = bot.select_action(s2, np.random.default_rng(555))
    np.testing.assert_array_equal(a1, a2)


def test_heuristic_and_search_find_immediate_hq_kill():
    g = Game(seed=11)
    p1 = g.current_player
    p2 = 3 - p1
    g.step(place_action(0, 4, 0))
    g.step(place_action(0, 9, 0))

    # Leave p2's HQ at 1 HP (cell 9), adjacent to p1's HQ (cell 4), give p1 a battle token
    g.cells[9, defs.COL_DMG] = HP[T_HQ] - 1
    p1_idx = p1 - 1
    p1_off = defs.PILES_OFF + p1_idx * defs.PILE_LEN
    p1_ptr = int(g.state[defs.PILE_PTR_OFF + p1_idx])
    g.state[p1_off + p1_ptr] = T_BATTLE

    for bot in (HeuristicBot(jitter=0.0), SearchBot(depth=2, beam_width=8, jitter=0.0)):
        act = bot.select_action(g.state, np.random.default_rng(1))
        assert int(act[defs.ACT_KIND]) == defs.ACT_TOKEN
        assert int(act[defs.ACT_HAND]) == 0


def test_heuristic_beats_random_decisively():
    res = play_match(HeuristicBot(), RandomBot(), n_games=20, seed=2025, validate=True)
    assert res.score_a >= 0.85, f"Expected HeuristicBot to crush RandomBot, got: {res.summary()}"


def test_search_beats_random_decisively():
    res = play_match(
        SearchBot(depth=2, beam_width=8), RandomBot(), n_games=20, seed=3035, validate=True
    )
    assert res.score_a >= 0.90, f"Expected SearchBot to crush RandomBot, got: {res.summary()}"


def run_tests():
    test_bots_never_mutate_state_and_play_legally()
    test_search_bot_does_not_peek_undrawn_piles()
    test_heuristic_and_search_find_immediate_hq_kill()
    test_heuristic_beats_random_decisively()
    test_search_beats_random_decisively()
    print("success for test_bots.py")


if __name__ == "__main__":
    run_tests()
