"""Cuts each kept surface's outline at the line where it meets a neighbour."""

import numpy as np
from scipy.spatial import cKDTree

from .regions import outline
from .surface import Surface

NEAR_M = 0.20
PARALLEL = np.cos(np.radians(10.0))
ONE_SIDED = 0.85  # a surface with less than this share on one side of a fold crosses it and is not cut


def clip(poly: np.ndarray, line: np.ndarray) -> np.ndarray:
    """The part of a convex polygon where line[0] a + line[1] b + line[2] >= 0 (Sutherland-Hodgman)."""
    d = poly @ line[:2] + line[2]
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if d[i] >= 0:
            out.append(poly[i])
        if (d[i] >= 0) != (d[j] >= 0):
            out.append(poly[i] + (poly[j] - poly[i]) * d[i] / (d[i] - d[j]))
    return np.array(out).reshape(-1, 2)


def fold_line(s: Surface, other: Surface) -> np.ndarray | None:
    """(alpha, beta, gamma), >= 0 on `s`'s own side of the fold with `other`; None where they do not meet."""
    if abs(s.n @ other.n) > PARALLEL or cKDTree(other.points).query(s.points)[0].min() > NEAR_M:
        return None
    line = np.array([other.n @ s.u, other.n @ s.v, other.n @ (s.c - other.c)])
    line /= np.linalg.norm(line[:2])
    a, b, _ = s.local(s.points)
    share = float(((np.stack([a, b], 1) @ line[:2] + line[2]) > 0).mean())
    if max(share, 1 - share) < ONE_SIDED:
        return None
    return line if share > 0.5 else -line


def cut(surfaces: list[Surface]) -> list[Surface]:
    """Sets every surface's polygon. Cells beyond a fold are left out before the outline is taken."""
    for s in surfaces:
        lines = [x for x in (fold_line(s, o) for o in surfaces if o is not s) if x is not None]
        keep = np.ones(len(s.solid), bool)
        for x in lines:
            keep &= s.solid @ x[:2] + x[2] > 0
        if keep.sum() > 30:
            s.solid = s.solid[keep]
        poly = outline(s)
        for x in lines:
            smaller = clip(poly, x)
            if len(smaller) >= 3:
                poly = smaller
        s.polygon = poly
    return surfaces
