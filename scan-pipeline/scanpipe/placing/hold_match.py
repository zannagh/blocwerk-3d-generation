"""Known holds against holds found in the scan, on one facet in 2D: first the shift along the facet that most of them
agree on (a vote over all pairs within reach), then pairs that are each other's nearest within a gate."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

REACH = 0.08  # m: the start may slide this far along the wall (rigid ICP on scan 3: 15 to 20 mm)
VOTE_CELL = 0.002
VOTE_BLUR = 2.0  # cells (4 mm)
RIVAL_APART = 0.025  # m: a rival shift is one at least this far from the best
SIZE_RATIO = 2.5  # a found blob more than this much bigger or smaller than a measured hold is not that hold


def votes(known_ab, found_ab) -> np.ndarray:
    """Vote map over shifts (found minus known) within REACH; row along b, column along a."""
    n = int(round(REACH / VOTE_CELL))
    out = np.zeros((2 * n + 1, 2 * n + 1))
    if len(known_ab) == 0 or len(found_ab) == 0:
        return out
    tree = cKDTree(found_ab)
    for i, near in enumerate(tree.query_ball_point(known_ab, REACH * np.sqrt(2))):
        d = found_ab[near] - known_ab[i]
        k = np.round(d / VOTE_CELL).astype(int) + n
        ok = (k >= 0).all(1) & (k <= 2 * n).all(1)
        np.add.at(out, (k[ok, 1], k[ok, 0]), 1.0)
    return ndimage.gaussian_filter(out, VOTE_BLUR, mode="constant") * 2 * np.pi * VOTE_BLUR ** 2


def shift(known_ab, found_ab) -> tuple[np.ndarray, float, float]:
    """(shift in metres to add to a known position, its support in holds, the best rival's support)."""
    v = votes(known_ab, found_ab)
    n = (v.shape[0] - 1) // 2
    y, x = np.unravel_index(v.argmax(), v.shape)
    rows, cols = np.indices(v.shape)
    far = np.hypot(rows - y, cols - x) * VOTE_CELL >= RIVAL_APART
    rival = float(v[far].max()) if far.any() else 0.0
    return np.array([(x - n) * VOTE_CELL, (y - n) * VOTE_CELL]), float(v[y, x]), rival


def sizes_agree(known_size, found_area) -> np.ndarray:
    """Per pair: True unless the hold was measured and the blob's area is far from it."""
    expected = np.pi / 4 * known_size[:, 0] * known_size[:, 1]
    ratio = found_area / np.where(np.isfinite(expected) & (expected > 0), expected, np.nan)
    return ~np.isfinite(ratio) | ((ratio < SIZE_RATIO ** 2) & (ratio > 1 / SIZE_RATIO ** 2))


def pairs(known_ab, found_ab, gate: float, known_size=None, found_area=None) -> np.ndarray:
    """(m, 2) index pairs (known, found) that are each other's nearest and within `gate` metres."""
    if len(known_ab) == 0 or len(found_ab) == 0:
        return np.zeros((0, 2), int)
    d, j = cKDTree(found_ab).query(known_ab, distance_upper_bound=gate)
    _, back = cKDTree(known_ab).query(found_ab, distance_upper_bound=gate)
    i = np.flatnonzero(np.isfinite(d))
    i = i[back[j[i]] == i]
    out = np.c_[i, j[i]].astype(int)
    if known_size is not None and found_area is not None and len(out):
        out = out[sizes_agree(known_size[out[:, 0]], found_area[out[:, 1]])]
    return out
