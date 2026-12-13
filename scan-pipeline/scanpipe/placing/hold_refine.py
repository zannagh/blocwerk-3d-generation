"""One similarity (rotation, shift, size) that puts the model's facets on the scanned surface (point to plane) and its
holds on the holds found in the scan (along their facet only: the plane term holds the wall's depth).

The two terms weigh the same in all; within each, rows are robustly down-weighted.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import icp
from .similarity import apply, inverse, parts

REACH = (0.03, 0.015)  # m: point-to-plane partners, coarse then fine
ROUNDS = 8  # per reach
HOLD_SCALE = 0.008  # m: holds further off than this count less (Cauchy)
HOLD_CUT = 0.03  # m: and further than this not at all
HOLD_WEIGHT = 1.0  # all holds together against all plane rows together
FOLDS = 5


@dataclass
class Surface:
    """The model's facets as points (model metres) and the scan's thinned surface (scan world)."""
    model_points: np.ndarray
    model_normals: np.ndarray
    scan_points: np.ndarray
    scan_normals: np.ndarray

    def __post_init__(self):
        self.tree = cKDTree(self.scan_points)


@dataclass
class Holds:
    """Matched holds: on the facet in the model (P, model metres), found in the scan (Q, scan world), and the facet's
    in-plane axes in the model (U, V)."""
    P: np.ndarray
    Q: np.ndarray
    U: np.ndarray
    V: np.ndarray

    def __len__(self):
        return len(self.P)

    def take(self, keep) -> "Holds":
        return Holds(self.P[keep], self.Q[keep], self.U[keep], self.V[keep])


def plane_rows(surface: Surface, M, reach):
    x, d, j, ok = icp.pairs(surface.model_points, surface.model_normals, surface.tree, surface.scan_normals, M, reach)
    if not ok.any():
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    w = (1 - (d[ok] / reach) ** 2) ** 2
    return x[ok], surface.scan_points[j[ok]], surface.scan_normals[j[ok]], w / max(w.sum(), 1e-12)


def in_plane(holds: Holds, M) -> np.ndarray:
    """(n, 2) where each found hold lies against its known one along the facet's u and v, metres in model units."""
    e = apply(inverse(M), holds.Q) - holds.P
    return np.c_[np.einsum("ij,ij->i", e, holds.U), np.einsum("ij,ij->i", e, holds.V)]


def hold_rows(holds: Holds, M):
    _, R, _ = parts(M)
    x = apply(M, holds.P)
    axes = [holds.U @ R.T, holds.V @ R.T]
    off = np.linalg.norm(np.stack([np.einsum("ij,ij->i", x - holds.Q, a) for a in axes], 1), axis=1)
    w = np.where(off < HOLD_CUT, 1 / (1 + (off / HOLD_SCALE) ** 2), 0.0)
    w = HOLD_WEIGHT * w / max(w.sum(), 1e-12)
    return np.r_[x, x], np.r_[holds.Q, holds.Q], np.r_[axes[0], axes[1]], np.r_[w, w]


def refine(M: np.ndarray, surface: Surface, holds: Holds, rounds: int = ROUNDS, scale: bool = True) -> np.ndarray:
    """M moved so that both the facets and the holds fit; unchanged where too little meets. Not `scale`: M's size
    stays as it is."""
    for reach in REACH:
        for _ in range(rounds):
            xs, qs, ms, ws = plane_rows(surface, M, reach)
            if len(xs) < 100 or len(holds) < 3:
                return M
            xh, qh, mh, wh = hold_rows(holds, M)
            M = icp.step(np.r_[xs, xh], np.r_[qs, qh], np.r_[ms, mh], np.r_[ws, wh], scale) @ M
    return M


def left_out(M: np.ndarray, surface: Surface, holds: Holds, scale: bool = True) -> np.ndarray:
    """(n, 2) in-plane error of every hold under a fit that did not use it (FOLDS groups). Each fold starts at M, which
    should be the pose before any refit: a fold started at the final fit would keep what the left-out holds pulled."""
    out = np.zeros((len(holds), 2))
    order = np.random.default_rng(0).permutation(len(holds))
    for k in range(FOLDS):
        test = np.zeros(len(holds), bool)
        test[order[k::FOLDS]] = True
        Mk = refine(M, surface, holds.take(~test), scale=scale)
        out[test] = in_plane(holds.take(test), Mk)
    return out
