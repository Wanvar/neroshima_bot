# board.py

import numpy as np

from . import defs

# --------------------------------------------------
# Constants
# --------------------------------------------------


# --------------------------------------------------
# Source of truth
# --------------------------------------------------

tiles_data = [
    [-1, -1, 2, 4, 1, -1],
    [-1, 0, 4, 6, 3, -1],
    [-1, -1, 5, 7, 4, 0],
    [-1, 1, 6, 8, -1, -1],
    [0, 2, 7, 9, 6, 1],
    [-1, -1, -1, 10, 7, 2],
    [1, 4, 9, 11, 8, 3],
    [2, 5, 10, 12, 9, 4],
    [3, 6, 11, 13, -1, -1],
    [4, 7, 12, 14, 11, 6],
    [5, -1, -1, 15, 12, 7],
    [6, 9, 14, 16, 13, 8],
    [7, 10, 15, 17, 14, 9],
    [8, 11, 16, -1, -1, -1],
    [9, 12, 17, 18, 16, 11],
    [10, -1, -1, -1, 17, 12],
    [11, 14, 18, -1, -1, 13],
    [12, 15, -1, -1, 18, 14],
    [14, 17, -1, -1, -1, 16],
]

NEIGHBORS = np.array(tiles_data, dtype=np.int8)
NEIGHBORS.setflags(write=False)

# 7 inner (non-edge) hexes where all 6 neighbors lie inside the board (legal Bomb targets!)
IS_INNER_CELL = np.all(NEIGHBORS >= 0, axis=1).astype(np.int8)
IS_INNER_CELL.setflags(write=False)
# --------------------------------------------------
# Direction geometry
# --------------------------------------------------


OPPOSITE = np.array(
    [(d + 3) % 6 for d in range(6)],
    dtype=np.int8,
)
OPPOSITE.setflags(write=False)

dir_data = [[0, -1], [1, -1], [1, 0], [0, 1], [-1, 1], [-1, 0]]

DIR_VEC = np.array(dir_data, dtype=np.int8)
DIR_VEC.setflags(write=False)


# --------------------------------------------------
# Coordinate derivation
# --------------------------------------------------
def _build_coords():
    coords = np.full((defs.N_CELLS, 2), 127, dtype=np.int8)

    coords[9] = (0, 0)

    queue = [9]
    head = 0

    while head < len(queue):
        i = queue[head]
        head += 1

        for d in range(defs.N_DIRS):
            j = int(NEIGHBORS[i, d])

            if j < 0:
                continue

            expected = coords[i] + DIR_VEC[d]

            if coords[j, 0] == 127:
                coords[j] = expected
                queue.append(j)
            else:
                assert np.array_equal(coords[j], expected), (
                    f"Inconsistent coordinates: {i=} {j=} {d=}"
                )

    assert len(queue) == 19
    assert np.all(coords != 127)
    assert len({tuple(x) for x in coords}) == defs.N_CELLS

    return coords


COORDS = _build_coords()
COORDS.setflags(write=False)


def _build_coord_to_cell():
    result = np.full((5, 5), -1, dtype=np.int8)

    for i in range(defs.N_CELLS):
        q, r = map(int, COORDS[i])

        assert -2 <= q <= 2
        assert -2 <= r <= 2

        result[q + 2, r + 2] = i

    return result


COORD_TO_CELL = _build_coord_to_cell()
COORD_TO_CELL.setflags(write=False)


# --------------------------------------------------
# Distance helper
# --------------------------------------------------
def _build_hex_dist():
    result = np.empty((19, 19), dtype=np.int8)

    for i in range(19):
        for j in range(19):
            dq = int(COORDS[j, 0]) - int(COORDS[i, 0])
            dr = int(COORDS[j, 1]) - int(COORDS[i, 1])

            result[i, j] = max(
                abs(dq),
                abs(dr),
                abs(dq + dr),
            )

    return result


HEX_DIST = _build_hex_dist()
HEX_DIST.setflags(write=False)

assert HEX_DIST[9, 9] == 0
assert HEX_DIST[9, 4] == 1
assert HEX_DIST[9, 0] == 2


# --------------------------------------------------
# Edge export
# --------------------------------------------------
def _build_edges():
    edges = []
    edge_dirs = []

    for src in range(defs.N_CELLS):
        for d in range(defs.N_DIRS):
            dst = int(NEIGHBORS[src, d])

            if dst < 0:
                continue

            edges.append((src, dst))
            edge_dirs.append(d)

    return (
        np.asarray(edges, dtype=np.int16).reshape(-1, 2),
        np.asarray(edge_dirs, dtype=np.int8),
    )


EDGES, EDGE_DIR = _build_edges()
EDGES.setflags(write=False)
EDGE_DIR.setflags(write=False)
N_EDGES = len(EDGES)

assert N_EDGES == 84


def _validate_neighbors():
    assert NEIGHBORS.shape == (defs.N_CELLS, defs.N_DIRS)

    assert np.all(
        (NEIGHBORS >= -1) &
        (NEIGHBORS < defs.N_CELLS)
    )

    for i in range(defs.N_CELLS):
        for d in range(defs.N_DIRS):
            j = int(NEIGHBORS[i, d])

            if j < 0:
                continue

            opposite = int(OPPOSITE[d])

            assert NEIGHBORS[j, opposite] == i

_validate_neighbors()


# --------------------------------------------------
# Pairwise hex relations REL[19, 19]
# --------------------------------------------------
# Encodes exact relative geometry between every pair of cells (i, j):
#   0      : self (dist == 0)
#   1..6   : adjacent neighbor in direction d (dist == 1)
#   7..12  : straight ray in direction d at dist == 2  (ranged line-of-sight)
#   13..18 : straight ray in direction d at dist == 3  (ranged line-of-sight)
#   19..24 : straight ray in direction d at dist == 4  (ranged line-of-sight)
#   25..30 : corner offset DIR_VEC[d] + DIR_VEC[(d+1)%6] (dist == 2, future corner attacks)
#   31     : other (off-ray / off-corner at dist >= 3)
REL_SELF = 0
REL_ADJ_OFF = 1
REL_RAY2_OFF = 7
REL_RAY3_OFF = 13
REL_RAY4_OFF = 19
REL_CORNER_OFF = 25
REL_OTHER = 31
N_REL = 32


def _build_rel():
    rel = np.full((defs.N_CELLS, defs.N_CELLS), REL_OTHER, dtype=np.int8)

    corner_vecs = [
        (
            int(DIR_VEC[d, 0]) + int(DIR_VEC[(d + 1) % defs.N_DIRS, 0]),
            int(DIR_VEC[d, 1]) + int(DIR_VEC[(d + 1) % defs.N_DIRS, 1]),
        )
        for d in range(defs.N_DIRS)
    ]

    for i in range(defs.N_CELLS):
        qi, ri = int(COORDS[i, 0]), int(COORDS[i, 1])
        for j in range(defs.N_CELLS):
            dq = int(COORDS[j, 0]) - qi
            dr = int(COORDS[j, 1]) - ri

            if dq == 0 and dr == 0:
                rel[i, j] = REL_SELF
                continue

            matched = False
            for d in range(defs.N_DIRS):
                vq, vr = int(DIR_VEC[d, 0]), int(DIR_VEC[d, 1])
                for step, off in (
                    (1, REL_ADJ_OFF),
                    (2, REL_RAY2_OFF),
                    (3, REL_RAY3_OFF),
                    (4, REL_RAY4_OFF),
                ):
                    if dq == step * vq and dr == step * vr:
                        rel[i, j] = off + d
                        matched = True
                        break
                if matched:
                    break

            if not matched:
                for d, (cq, cr) in enumerate(corner_vecs):
                    if dq == cq and dr == cr:
                        rel[i, j] = REL_CORNER_OFF + d
                        break

    return rel


REL = _build_rel()
REL.setflags(write=False)


def _validate_rel():
    assert REL.shape == (defs.N_CELLS, defs.N_CELLS)
    assert np.all((REL >= 0) & (REL < N_REL))
    for i in range(defs.N_CELLS):
        assert REL[i, i] == REL_SELF
        for d in range(defs.N_DIRS):
            j = int(NEIGHBORS[i, d])
            if j >= 0:
                assert REL[i, j] == REL_ADJ_OFF + d
                assert REL[j, i] == REL_ADJ_OFF + int(OPPOSITE[d])
    # Center cell 9 -> cell 0 is 2 steps in dir 0 (straight ray)
    assert REL[9, 0] == REL_RAY2_OFF + 0
    # Top cell 0 -> bottom cell 18 is 4 steps in dir 3 (full-board straight ray)
    assert REL[0, 18] == REL_RAY4_OFF + 3


_validate_rel()


# --------------------------------------------------
# Straight-line ray table RAYS[19, 6, MAX_RAY_LEN]
# --------------------------------------------------
def _build_rays():
    rays = np.full((defs.N_CELLS, defs.N_DIRS, defs.MAX_RAY_LEN), defs.NEIGHBOR_NONE, dtype=np.int8)
    ray_len = np.zeros((defs.N_CELLS, defs.N_DIRS), dtype=np.int8)

    for c in range(defs.N_CELLS):
        for d in range(defs.N_DIRS):
            cur = c
            step = 0
            while step < defs.MAX_RAY_LEN:
                nxt = int(NEIGHBORS[cur, d])
                if nxt < 0:
                    break
                rays[c, d, step] = nxt
                cur = nxt
                step += 1
            ray_len[c, d] = step
            # Ensure no cell is reachable beyond MAX_RAY_LEN along a straight ray
            assert int(NEIGHBORS[cur, d]) == defs.NEIGHBOR_NONE

    return rays, ray_len


RAYS, RAY_LEN = _build_rays()
RAYS.setflags(write=False)
RAY_LEN.setflags(write=False)


def _validate_rays():
    assert RAYS.shape == (defs.N_CELLS, defs.N_DIRS, defs.MAX_RAY_LEN)
    assert RAY_LEN.shape == (defs.N_CELLS, defs.N_DIRS)
    for c in range(defs.N_CELLS):
        for d in range(defs.N_DIRS):
            assert RAYS[c, d, 0] == NEIGHBORS[c, d]
            ln = int(RAY_LEN[c, d])
            for s in range(ln):
                tgt = int(RAYS[c, d, s])
                assert tgt >= 0
                assert HEX_DIST[c, tgt] == s + 1
            for s in range(ln, defs.MAX_RAY_LEN):
                assert RAYS[c, d, s] == defs.NEIGHBOR_NONE
    assert tuple(int(x) for x in RAYS[0, 3]) == (4, 9, 14, 18)
    assert int(RAY_LEN[0, 3]) == 4
    assert tuple(int(x) for x in RAYS[9, 0]) == (4, 0, -1, -1)
    assert int(RAY_LEN[9, 0]) == 2


_validate_rays()


# --------------------------------------------------
# Exact C6 rotational symmetries ROT_CELL[6, 19]
# --------------------------------------------------
# Rotating axial coordinates (q, r) by +60 deg clockwise (dir d -> (d+1)%6)
# maps (q, r) -> (-r, q + r). All 6 rotations are exact symmetries of the game.
def _build_rot_cell():
    rot_cell = np.empty((defs.N_ROTS, defs.N_CELLS), dtype=np.int8)
    for c in range(defs.N_CELLS):
        q, r = int(COORDS[c, 0]), int(COORDS[c, 1])
        for step in range(defs.N_ROTS):
            dst = int(COORD_TO_CELL[q + 2, r + 2])
            assert dst >= 0
            rot_cell[step, c] = dst
            q, r = -r, q + r
    return rot_cell


ROT_CELL = _build_rot_cell()
ROT_CELL.setflags(write=False)


def _validate_rot_cell():
    assert ROT_CELL.shape == (defs.N_ROTS, defs.N_CELLS)
    for step in range(defs.N_ROTS):
        assert len(set(int(x) for x in ROT_CELL[step])) == defs.N_CELLS
        for c in range(defs.N_CELLS):
            c_rot = int(ROT_CELL[step, c])
            for d in range(defs.N_DIRS):
                nb = int(NEIGHBORS[c, d])
                nb_rot = int(NEIGHBORS[c_rot, (d + step) % defs.N_DIRS])
                if nb < 0:
                    assert nb_rot < 0
                else:
                    assert nb_rot == int(ROT_CELL[step, nb])


_validate_rot_cell()