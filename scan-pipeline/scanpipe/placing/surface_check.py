"""Whether a placed model's main facet lies on the scan's own surface: the check both ways of placing end with."""

import numpy as np

from ..facets import Facet
from ..findfacets.planes import refit
from .similarity import angle_deg, apply, inverse

MAX_PLANE_DEG, MAX_PLANE_MM = 1.0, 20.0
NEAR_M, MIN_POINTS = 0.06, 500


def plane_numbers(main: Facet, M, points) -> dict:
    """The scan's plane where the main facet was placed, against the facet, in model coordinates."""
    new = apply(inverse(M), points)
    a, b, h = main.to_abn(new)
    on = (a > main.a0) & (a < main.a1) & (b > main.b0) & (b < main.b1) & (np.abs(h) < NEAR_M)
    if on.sum() < MIN_POINTS:
        return {"main_plane_deg": 180.0, "main_plane_mm": 999.0}
    centre = main.point((main.a0 + main.a1) / 2, (main.b0 + main.b1) / 2)
    c, n = refit(new[on], centre + float(np.median(h[on])) * main.n, main.n, 0.015)  # start where the points are
    return {"main_plane_deg": round(angle_deg(n, main.n), 2), "main_plane_mm": round(float((c - centre) @ main.n) * 1000, 1)}


def plane_checks(numbers: dict) -> list:
    return [(numbers["main_plane_deg"] <= MAX_PLANE_DEG,
             f"the main wall is turned by {numbers['main_plane_deg']} degrees against the scanned surface"),
            (abs(numbers["main_plane_mm"]) <= MAX_PLANE_MM,
             f"the main wall is {numbers['main_plane_mm']} mm off the scanned surface")]


def plane_warnings(numbers: dict) -> list[str]:
    """For a placement by holds the plane check is a warning: the holds fixed the placement, the plane only judges
    it."""
    return [] if all(ok for ok, _ in plane_checks(numbers)) else ["main-plane-off"]
