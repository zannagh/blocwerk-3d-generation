"""Cuts each kept surface's outline at the line where it meets a neighbour, only where the neighbour really is."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .regions import outline
from .surface import Surface

NEAR_M = 0.20
MIN_FOLD_DEG = 4.0  # flatter folds have no sharp line
PLAIN_FOLD_DEG = 15.0  # a plain neighbour (room wall, ceiling) folding away at least this much ends the outline
MAX_LOSS = 0.05  # a cut that would take more of the surface's own points is not made
EDGE_M = 0.06  # cells this near the fold line are the edge
END_M = 0.15  # the neighbour must reach this close to both ends of the surface along the fold
HOLLOW = 1.2  # an outline this much bigger than the surface's cells covers other things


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


def spans(s: Surface, other: Surface, line: np.ndarray, beyond: np.ndarray) -> bool:
    """Whether `other` is there along the whole stretch of fold that bounds `s` (and what lies beyond it)."""
    along = np.array([-line[1], line[0]])
    a, b, h = s.local(other.points)
    at_fold = np.stack([a, b], 1)[np.abs(h) < NEAR_M]
    if len(at_fold) < 20:
        return False
    lo, hi = np.percentile(at_fold @ along, [1, 99])
    edge = s.solid[np.abs(s.solid @ line[:2] + line[2]) < EDGE_M]
    mine = np.concatenate([edge, beyond]) @ along
    return len(mine) == 0 or bool(lo < mine.min() + END_M and hi > mine.max() - END_M)


def fold_line(s: Surface, other: Surface) -> tuple[np.ndarray | None, str | None]:
    """((alpha, beta, gamma), >= 0 on `s`'s own side; or None) and why a fold was left uncut."""
    if abs(s.n @ other.n) > np.cos(np.radians(MIN_FOLD_DEG)):
        return None, None
    if cKDTree(other.points).query(s.points)[0].min() > NEAR_M:
        return None, None
    line = np.array([other.n @ s.u, other.n @ s.v, other.n @ (s.c - other.c)])
    line /= np.linalg.norm(line[:2])
    a, b, _ = s.local(s.points)
    share = float(((np.stack([a, b], 1) @ line[:2] + line[2]) > 0).mean())
    line, share = (line, share) if share > 0.5 else (-line, 1 - share)
    beyond = s.solid[s.solid @ line[:2] + line[2] < 0]
    if len(beyond) == 0:
        return line, None
    if 1 - share > MAX_LOSS:
        return None, f"goes on {1 - share:.0%} past a neighbour: not cut there"
    if not spans(s, other, line, beyond):
        return None, "goes past a shorter neighbour: not cut there"
    return line, None


def to_fold(poly: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Corners less than EDGE_M inside the fold are moved onto it: the cells stop up to half a cell short, and at a
    shallow fold the neighbour's plane takes the last few centimetres of points."""
    d = poly @ line[:2] + line[2]
    near = (d > 0) & (d < EDGE_M)
    return poly - np.where(near, d, 0)[:, None] * line[:2]


def convex(poly: np.ndarray) -> np.ndarray:
    """The convex hull, without corners that lie on a straight edge (moving corners can bend it slightly)."""
    if len(poly) < 3:
        return poly
    hull = cv2.convexHull(poly.astype(np.float32))[:, 0].astype(float)
    keep = cv2.approxPolyDP(hull.astype(np.float32), 0.002, True)[:, 0].astype(float)
    return keep if len(keep) >= 3 else hull


def area(poly: np.ndarray) -> float:
    x, y = poly.T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def cut_one(s: Surface, others: list[Surface]):
    lines = []
    for o in others:
        line, note = fold_line(s, o)
        lines += [] if line is None else [line]
        s.notes += [note] if note else []
    keep = np.ones(len(s.solid), bool)
    for x in lines:
        keep &= s.solid @ x[:2] + x[2] > 0
    cells = s.solid[keep]
    if len(cells) > 30:
        poly = outline(cells)
        for x in lines:
            poly = to_fold(clip(poly, x), x)
        poly = convex(poly)
    if len(cells) <= 30 or len(poly) < 3:
        s.notes.append("cuts would leave nothing: not cut")
        cells, poly = s.solid, outline(s.solid)
    covered = len(cells) * (s.area / len(s.solid))
    if area(poly) > HOLLOW * covered:
        s.notes.append(f"outline covers {area(poly) - covered:.1f} m2 that is not this surface")
    return cells, poly


def folds_away(s: Surface, plain: Surface) -> bool:
    return abs(s.n @ plain.n) < np.cos(np.radians(PLAIN_FOLD_DEG))


def cut(surfaces: list[Surface], plain: list[Surface] = ()) -> list[Surface]:
    """Sets every surface's outline and notes; all cuts see the uncut neighbours. `plain` surfaces (room walls,
    ceilings) cut only where they fold away by PLAIN_FOLD_DEG or more."""
    results = [cut_one(s, [o for o in surfaces if o is not s] + [o for o in plain if folds_away(s, o)])
               for s in surfaces]
    for s, (cells, poly) in zip(surfaces, results):
        s.solid, s.polygon = cells, poly
    return surfaces
