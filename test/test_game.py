import numpy as np

from src.nhex import defs
from src.nhex.encode import v1 as encode_v1
from src.nhex.game import Game, place_action, random_game
from src.nhex.tiles import HP, T_HQ, TILE_ID


def test_encode_v1_matches_legacy_layout():
    g = Game(seed=1)
    p1 = g.current_player
    p2 = 3 - p1
    g.step(place_action(0, 4, 0))
    g.step(place_action(0, 9, 0))

    # Add a P1 warrior at cell 0 rot 1 (attacks at dirs 1, 2; init 2; hp 1)
    g.cells[0] = [TILE_ID["warrior"], defs.OWNER_P1, 1, 0]
    # Add a P2 tough_one at cell 1 rot 0 (attacks at dirs 0(2), 2(1); init 1; hp 2; dmg 1)
    g.cells[1] = [TILE_ID["tough_one"], defs.OWNER_P2, 0, 1]

    enc = g.encode_v1()
    assert enc.shape == (defs.N_CELLS, 34)
    assert enc.dtype == np.float32

    # Cell 0: P1 warrior -> block 0..16 populated, 17..33 all zeros
    assert np.all(enc[0, 17:] == 0.0)
    assert np.isclose(enc[0, 1], 1.0 / 3.0)
    assert np.isclose(enc[0, 2], 1.0 / 3.0)
    assert enc[0, 6 + 2] == 1.0
    assert enc[0, 12] == 1.0
    assert enc[0, 13] == 0.0
    assert enc[0, 14] == 1.0
    assert np.isclose(enc[0, 15], 1.0 / 3.0)
    assert enc[0, 16] == 0.0

    # Cell 1: P2 tough_one -> block 17..33 populated, 0..16 all zeros
    assert np.all(enc[1, :17] == 0.0)
    assert np.isclose(enc[1, 17 + 0], 2.0 / 3.0)
    assert np.isclose(enc[1, 17 + 2], 1.0 / 3.0)
    assert enc[1, 17 + 6 + 1] == 1.0
    assert enc[1, 17 + 12] == 1.0
    assert enc[1, 17 + 13] == 1.0
    assert enc[1, 17 + 14] == 1.0
    assert np.isclose(enc[1, 17 + 15], 2.0 / 3.0)
    assert np.isclose(enc[1, 17 + 16], 1.0 / 3.0)

    # Empty cell 2 -> all zeros
    assert np.all(enc[2] == 0.0)

    # Batch encode_states matches encode_v1
    batch = encode_v1.encode_states(g.state[None])
    np.testing.assert_array_equal(batch[0], enc)


def test_render_and_formatting():
    g = random_game(seed=3)
    assert g.done
    board_plain = g.render(use_color=False)
    assert "________" in board_plain
    assert len(board_plain.splitlines()) == 31

    board_battle = g.render(show_last_battle=True, use_color=False)
    assert "________" in board_battle

    hand_str = g.render_hand()
    assert hand_str.startswith("[") and hand_str.endswith("]")

    g2 = Game(seed=5)
    act = g2.legal_actions()[0]
    fmt = g2.format_action(act)
    assert "PLACE" in fmt and "hq" in fmt

    # Determinization copy keeps visible hands identical
    d = g2.determinized(seed=999)
    np.testing.assert_array_equal(d.hand(defs.OWNER_P1), g2.hand(defs.OWNER_P1))
    np.testing.assert_array_equal(d.hand(defs.OWNER_P2), g2.hand(defs.OWNER_P2))


def run_tests():
    test_encode_v1_matches_legacy_layout()
    test_render_and_formatting()
    print("success for test_game.py")


if __name__ == "__main__":
    run_tests()
