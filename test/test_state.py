import numpy as np

from src.nhex import defs
from src.nhex.engine import rules, state
from src.nhex.tiles import DECK_COUNT, T_HQ, T_NONE


def make_state():
    return np.zeros(defs.STATE_LEN, dtype=np.int8)


def player_offsets(player):
    idx = player - 1

    pile_off = defs.PILES_OFF + idx * defs.PILE_LEN
    ptr_off = defs.PILE_PTR_OFF + idx
    hand_len_off = defs.HAND_LEN_OFF + idx

    return pile_off, ptr_off, hand_len_off


def unseen_counts(s, player):
    out = np.zeros(defs.N_TILE_TYPES, dtype=np.int8)
    state.unseen_counts(s, player, out)
    return out.astype(np.int64)


def pile_segment(s, player):
    pile_off, _, _ = player_offsets(player)
    return s[pile_off:pile_off + defs.PILE_LEN]


def expected_deck_counts():
    expected = np.asarray(DECK_COUNT, dtype=np.int64).copy()
    expected[T_HQ] = 0
    expected[T_NONE] = 0
    return expected


def test_new_game():
    s = make_state()
    state.new_game(s, 12345)

    assert s.dtype == np.int8
    assert len(s) == defs.STATE_LEN

    # Meta
    assert s[defs.META_PHASE] == defs.PHASE_SETUP
    assert s[defs.META_STAGE] == defs.STAGE_PLACE
    assert s[defs.META_PLACEMENTS_LEFT] == 1
    assert s[defs.META_DONE] == 0
    assert s[defs.META_WINNER] == 0

    # Pile każdego gracza
    expected = expected_deck_counts()

    for player in (1, 2):
        pile_off, ptr_off, hand_len_off = player_offsets(player)

        pile = pile_segment(s, player)

        assert s[ptr_off] == 0
        assert s[hand_len_off] == 1

        # HQ jest jedynym kaflem w ręce
        assert s[pile_off] == T_HQ

        # Reszta pile zawiera pełną talię
        deck = pile[1:].astype(np.int64)
        counts = np.bincount(
            deck,
            minlength=defs.N_TILE_TYPES,
        )

        assert counts[T_NONE] == 0
        assert counts[T_HQ] == 0

        np.testing.assert_array_equal(counts, expected)


def test_new_game_deterministic():
    a = make_state()
    b = make_state()

    state.new_game(a, 777)
    state.new_game(b, 777)

    np.testing.assert_array_equal(a, b)


def test_draw_to():
    s = make_state()
    state.new_game(s, 12345)

    player = 1
    _, ptr_off, hand_len_off = player_offsets(player)

    before = unseen_counts(s, player)

    # HQ jest na ręce, więc dociąg do 3 powinien dobrać 2.
    rules.draw_to(s, player, 3)

    assert s[ptr_off] == 0
    assert s[hand_len_off] == 3

    after = unseen_counts(s, player)

    np.testing.assert_array_equal(
        before - after,
        np.bincount(
            s[
                defs.PILES_OFF + (player - 1) * defs.PILE_LEN + 1:
                defs.PILES_OFF + (player - 1) * defs.PILE_LEN + 3
            ].astype(np.int64),
            minlength=defs.N_TILE_TYPES,
        ),
    )

    # Dociąg do niższego celu niczego nie zmienia.
    pile_before = pile_segment(s, player).copy()
    rules.draw_to(s, player, 1)

    np.testing.assert_array_equal(
        pile_segment(s, player),
        pile_before,
    )
    assert s[hand_len_off] == 3


def test_unseen_counts_after_draw():
    s = make_state()
    state.new_game(s, 12345)

    player = 1
    before = unseen_counts(s, player)

    rules.draw_to(s, player, 2)

    after = unseen_counts(s, player)

    pile_off, ptr_off, hand_len_off = player_offsets(player)
    ptr = int(s[ptr_off])
    hand_len = int(s[hand_len_off])

    drawn = s[
        pile_off + ptr + 1:
        pile_off + ptr + hand_len
    ].astype(np.int64)

    expected = before.copy()
    for tile in drawn:
        expected[tile] -= 1

    np.testing.assert_array_equal(after, expected)


def test_determinize_for_both_players():
    original = make_state()
    state.new_game(original, 12345)

    # Symulujemy zużycie HQ i dobranie dwóch kafli
    # dla każdego gracza. W ten sposób testujemy
    # również determinization przy niepustej ręce.
    for player in (1, 2):
        _, ptr_off, hand_len_off = player_offsets(player)

        original[ptr_off] = 1
        original[hand_len_off] = 2

    board_before = original[:defs.BOARD_LEN].copy()

    for viewer in (1, 2):
        s = original.copy()

        viewer_pile_before = pile_segment(s, viewer).copy()
        viewer_ptr_before = s[defs.PILE_PTR_OFF + viewer - 1]
        viewer_len_before = s[defs.HAND_LEN_OFF + viewer - 1]

        unseen_before = {
            player: unseen_counts(s, player)
            for player in (1, 2)
        }

        state.determinize_for(s, viewer, 98765)

        # Plansza bez zmian
        np.testing.assert_array_equal(
            s[:defs.BOARD_LEN],
            board_before,
        )

        # Cała pile obserwatora bez zmian
        np.testing.assert_array_equal(
            pile_segment(s, viewer),
            viewer_pile_before,
        )

        assert s[defs.PILE_PTR_OFF + viewer - 1] == viewer_ptr_before
        assert s[defs.HAND_LEN_OFF + viewer - 1] == viewer_len_before

        # Multizbiory nieznanych kafli obu graczy zachowane
        for player in (1, 2):
            np.testing.assert_array_equal(
                unseen_counts(s, player),
                unseen_before[player],
            )


def test_determinize_preserves_known_prefix():
    s = make_state()
    state.new_game(s, 12345)

    player = 2
    pile_off, ptr_off, hand_len_off = player_offsets(player)

    # Ustawiamy niepusty prefiks zużyty i rękę.
    s[ptr_off] = 2
    s[hand_len_off] = 2

    known_end = int(s[ptr_off] + s[hand_len_off])
    prefix_before = s[pile_off:pile_off + known_end].copy()

    state.determinize_for(s, 1, 555)

    np.testing.assert_array_equal(
        s[pile_off:pile_off + known_end],
        prefix_before,
    )


def run_tests():
    test_new_game()
    test_new_game_deterministic()
    test_draw_to()
    test_unseen_counts_after_draw()
    test_determinize_for_both_players()
    test_determinize_preserves_known_prefix()

    print("success for test_state.py")


if __name__ == "__main__":
    run_tests()