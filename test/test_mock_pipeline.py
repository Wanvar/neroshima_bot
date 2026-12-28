import numpy as np
import torch

from src.nhex import board, defs
from src.nhex.datagen.battle_mock import generate_battle_samples
from src.nhex.encode import v2 as encode_v2
from src.nhex.models.hex_gnn import HexGNN
from src.nhex.models.hex_hybrid import HexHybrid
from src.nhex.models.neuromer import Neuromer
from src.nhex.models.rel_neuromer import RelNeuromer
from src.nhex.tiles import TILE_ID


def test_encode_v2_layout():
    cells = np.zeros((1, defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    # Cell 0: P1 heavy_gunner (init [1, 2], melee [1,0,0,0,0,0], ranged [0,0,1,0,1,0], hp 2, dmg 0)
    cells[0, 0] = [TILE_ID["heavy_gunner"], defs.OWNER_P1, 0, 0]
    # Cell 1: P2 railgun (init [1], piercing [2,0,0,0,0,0] at rot 1 -> [0,2,0,0,0,0], hp 2, dmg 1)
    cells[0, 1] = [TILE_ID["railgun"], defs.OWNER_P2, 1, 1]

    enc = encode_v2.encode_cells(cells)
    assert enc.shape == (1, defs.N_CELLS, 30)
    assert enc.dtype == np.float32

    # Cell 0: init [1, 2]
    np.testing.assert_array_equal(enc[0, 0, 0:8], [0, 1, 1, 0, 0, 0, 0, 0])
    # Cell 0: melee [0.5, 0, 0, 0, 0, 0], ranged [0, 0, 0.5, 0, 0.5, 0], piercing all 0
    np.testing.assert_allclose(enc[0, 0, 8:14], [0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(enc[0, 0, 14:20], [0.0, 0.0, 0.5, 0.0, 0.5, 0.0])
    np.testing.assert_allclose(enc[0, 0, 20:26], [0.0] * 6)
    np.testing.assert_array_equal(enc[0, 0, 26:28], [1.0, 0.0])
    assert np.isclose(enc[0, 0, 28], 1.0)
    assert np.isclose(enc[0, 0, 29], 0.0)

    # Cell 1: init [1], melee 0, ranged 0, piercing [0, 1.0, 0, 0, 0, 0]
    np.testing.assert_array_equal(enc[0, 1, 0:8], [0, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(enc[0, 1, 8:14], [0.0] * 6)
    np.testing.assert_allclose(enc[0, 1, 14:20], [0.0] * 6)
    np.testing.assert_allclose(enc[0, 1, 20:26], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(enc[0, 1, 26:28], [0.0, 1.0])
    assert np.isclose(enc[0, 1, 28], 1.0)
    assert np.isclose(enc[0, 1, 29], 0.5)

    # Empty cell 2 -> all zeros
    assert np.all(enc[0, 2] == 0.0)

    # Flat mode
    flat = encode_v2.encode_cells(cells, flat=True)
    assert flat.shape == (1, defs.N_CELLS * 30)


def test_datagen_determinism_and_balance():
    X1, Y1 = generate_battle_samples(256, seed=123)
    X2, Y2 = generate_battle_samples(256, seed=123)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(Y1, Y2)

    p1_counts = X1[:, :, encode_v2.OWNER_OFF].sum(axis=1)
    p2_counts = X1[:, :, encode_v2.OWNER_OFF + 1].sum(axis=1)
    assert np.all(p1_counts + p2_counts == 19)
    assert np.all(np.abs(p1_counts - p2_counts) == 1)
    assert np.all((Y1 >= -1.0) & (Y1 <= 1.0))

    # Ensure ranged & piercing channels are actually populated across the sample
    assert X1[:, :, encode_v2.RANGED_OFF: encode_v2.PIERCING_OFF].sum() > 0
    assert X1[:, :, encode_v2.PIERCING_OFF: encode_v2.OWNER_OFF].sum() > 0


def test_models_forward():
    x = torch.randn(8, defs.N_CELLS, encode_v2.FEATURE_DIM, requires_grad=True)

    for model in (
        Neuromer(input_dim=encode_v2.FEATURE_DIM, d_model=64, nhead=4, num_layers=3, dropout=0.1),
        HexGNN(input_dim=encode_v2.FEATURE_DIM, d_model=64, d_edge=48, num_layers=4, dropout=0.1),
        RelNeuromer(input_dim=encode_v2.FEATURE_DIM, d_model=64, nhead=8, num_layers=4, dropout=0.1),
        HexHybrid(input_dim=encode_v2.FEATURE_DIM, d_model=64, d_edge=32, nhead=8, num_layers=4, dropout=0.1),
    ):
        out = model(x)
        assert out.shape == (8, 1)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        x.grad.zero_()
        assert model(x.detach().reshape(8, -1)).shape == (8, 1)


def test_board_rel_and_rays():
    assert board.REL[0, 0] == board.REL_SELF
    assert board.REL[0, 4] == board.REL_ADJ_OFF + 3
    assert board.REL[0, 9] == board.REL_RAY2_OFF + 3
    assert board.REL[0, 14] == board.REL_RAY3_OFF + 3
    assert board.REL[0, 18] == board.REL_RAY4_OFF + 3
    assert tuple(int(v) for v in board.RAYS[0, 3]) == (4, 9, 14, 18)


def run_tests():
    test_encode_v2_layout()
    test_datagen_determinism_and_balance()
    test_models_forward()
    test_board_rel_and_rays()
    print("success for test_mock_pipeline.py")


if __name__ == "__main__":
    run_tests()
