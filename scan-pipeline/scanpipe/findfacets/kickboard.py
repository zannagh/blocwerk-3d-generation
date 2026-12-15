"""A kickboard: the low, nearly vertical board under a wall surface, joined along that surface's bottom edge. Its plane
is fitted without its lowest band, where a mat leaning on it pulls the plane forward."""

import numpy as np

from . import planes, regions
from .select import KICK_TILT, KICK_WIDTH, joins
from .surface import Surface, axes

MAX_HEIGHT_M = 0.6  # a taller board, or one whose top is higher above the floor, is a panel of its own
BELOW_M = 0.10  # its top is this near the bottom of the surface above it
MAT_BAND_M = 0.05


def under(s: Surface, above: Surface, floor: float | None) -> bool:
    width, height = s.size()
    if abs(s.tilt) >= KICK_TILT or width <= KICK_WIDTH or height > MAX_HEIGHT_M:
        return False
    top = float(np.percentile(s.points[:, 1], 99))
    if floor is not None and top - floor >= MAX_HEIGHT_M:
        return False
    return abs(top - float(np.percentile(above.points[:, 1], 1))) < BELOW_M and joins(s, above)


def mark(kept: list[Surface], floor: float | None) -> list[Surface]:
    """Sets `kickboard` on every kept surface (not the main one) that is a kickboard under another kept surface."""
    for s in kept[1:]:
        s.kickboard = any(under(s, a, floor) for a in kept if a is not s)
    return [s for s in kept if s.kickboard]


def refit(s: Surface, points: np.ndarray) -> Surface:
    """The plane again from the points above the mat band; cells, relief and holds measured anew."""
    b = s.local(s.points)[1]
    above = s.points[b > np.percentile(b, 1) + MAT_BAND_M]
    s.c, s.n = planes.refit(above, s.c, s.n, planes.TOL / 2)
    s.u, s.v = axes(s.n)
    return regions.measure(s, points)
