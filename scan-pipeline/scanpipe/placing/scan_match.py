"""Matches a scan to the wall's reference scan by shape (main plane, height picture, then all points), or refuses."""

import numpy as np
from scipy.spatial import cKDTree

from ..facets import Facet
from ..findfacets.planes import refit
from ..findfacets.surface import Surface
from . import icp, relief
from .reference import CLOUD_CELL, Reference
from .refusal import require
from .similarity import angle_deg, apply, inverse, parts, scale_check

LEAN_DEG = 3.0  # a candidate for the main wall may lean this much differently
MIN_CORRELATION, MIN_LEAD = 0.45, 1.1  # of the height pictures; lead over the best other position
MAX_PLANE_DEG, MAX_PLANE_MM = 1.0, 20.0
NEAR_M = 0.015
MIN_WALL_SHARE, MIN_HOLD_SHARE = 0.50, 0.60  # reference points (all; those on holds) found again
HOLD_M = 0.02
HALVES_MM = 6.0  # two fits, each on one half of the wall, may put the main wall at most this far apart
MIN_TILES, MIN_TILE_NCC, MIN_TILE_SHARE = 8, 0.5, 0.60  # 40 cm squares whose heights still look alike
MAX_POINTS = 60000


def rectangle(f: Facet) -> tuple:
    return f.a0, f.a1, f.b0, f.b1


def as_facet(s: Surface) -> Facet:
    """A found surface with its plane coordinates (origin at its point c)."""
    return Facet("new", "new", s.c, s.u, s.v, s.n, *s.box())


def lean_deg(up_part: float) -> float:
    return float(np.degrees(np.arcsin(np.clip(-up_part, -1, 1))))


def start(main: Facet, ref_map, surface: Surface, points):
    """(correlation, rival, model to world) with the main facet laid on a found surface where the heights agree best."""
    f, pad = as_facet(surface), 0.3
    box = (f.a0 - pad, f.a1 + pad, f.b0 - pad, f.b1 + pad)
    dx, dy, best, rival = relief.shift_search(ref_map, relief.height_map(points, f, box))
    M = np.eye(4)
    M[:3, :3] = np.stack([f.u, f.v, f.n], 1) @ np.stack([main.u, main.v, main.n])
    zero = f.point(box[0] - main.a0 + dx, box[2] - main.b0 + dy)  # where the main facet's (0, 0) lands
    M[:3, 3] = zero - M[:3, :3] @ main.origin
    return best, rival, M


def best_start(ref: Reference, surfaces: list[Surface], points, numbers: dict) -> np.ndarray:
    main = ref.facets[0]
    ref_map = relief.height_map(ref.points, main, rectangle(main))
    alike = [s for s in surfaces if abs(s.tilt - lean_deg(main.n[2])) < LEAN_DEG]
    require([(bool(alike), f"no surface leans like the main wall ({lean_deg(main.n[2]):.0f} degrees)")], numbers)
    best, rival, M = max((start(main, ref_map, s, points) for s in alike), key=lambda x: x[0])
    numbers.update({"height_correlation": round(best, 3), "best_other_position": round(rival, 3)})
    require([(best >= MIN_CORRELATION, f"the holds' heights do not match (correlation {best:.2f}, limit {MIN_CORRELATION})"),
             (best >= MIN_LEAD * rival, f"another position fits almost as well ({rival:.2f} against {best:.2f})")], numbers)
    return M


def left_out_block(main: Facet, p) -> np.ndarray:
    """Chessboard of 40 cm blocks on the main wall: True on one half, False on the other."""
    a, b, _ = main.to_abn(p)
    size = relief.TILE * relief.CELL
    return (np.floor((a - main.a0) / size) + np.floor((b - main.b0) / size)) % 2 == 1


def tile_numbers(ref: Reference, M, points) -> dict:
    """How many 40 cm squares of the main wall still look alike (moved holds, another wall: few)."""
    main = ref.facets[0]
    new_map = relief.height_map(apply(inverse(M), points), main, rectangle(main))
    t = relief.tiles(relief.height_map(ref.points, main, rectangle(main)), new_map)
    return {"tiles": len(t), "tiles_alike": round(float((t[:, 3] > MIN_TILE_NCC).mean()), 3) if len(t) else 0.0}


def halves_apart_mm(main: Facet, Ma, Mb) -> float:
    """Largest distance between where two placements put the main wall (corners and middle)."""
    a, b = np.meshgrid(np.linspace(main.a0, main.a1, 5), np.linspace(main.b0, main.b1, 5))
    x = main.point(a.ravel(), b.ravel())
    return round(float(np.linalg.norm(apply(Ma, x) - apply(Mb, x), axis=1).max()) * 1000, 1)


def shares(ref: Reference, M, points) -> dict:
    """How much of the reference is found again: all of the wall, and the things standing out of the main plane."""
    main = ref.facets[0]
    new = apply(inverse(M), points)
    gone = cKDTree(new).query(ref.points, distance_upper_bound=NEAR_M)[0] >= NEAR_M
    a, b, h = main.to_abn(ref.points)
    hold = (a > main.a0) & (a < main.a1) & (b > main.b0) & (b < main.b1) & (h > HOLD_M)
    return {"wall_found_again": round(float(1 - gone.mean()), 3),
            "holds_found_again": round(float(1 - gone[hold].mean()), 3) if hold.any() else 0.0}


def plane_numbers(ref: Reference, M, points) -> dict:
    """The new main plane against the reference's, in the model."""
    main = ref.facets[0]
    new = apply(inverse(M), points)
    a, b, h = main.to_abn(new)
    on = (a > main.a0) & (a < main.a1) & (b > main.b0) & (b < main.b1) & (np.abs(h) < 0.06)
    if on.sum() < 500:
        return {"main_plane_deg": 180.0, "main_plane_mm": 999.0}
    centre = main.point((main.a0 + main.a1) / 2, (main.b0 + main.b1) / 2)
    c, n = refit(new[on], centre, main.n, 0.015)
    return {"main_plane_deg": round(angle_deg(n, main.n), 2), "main_plane_mm": round(float((c - centre) @ main.n) * 1000, 1)}


def decide(numbers: dict):
    n = numbers
    require([scale_check(n["scale"]),
             (n["main_plane_deg"] <= MAX_PLANE_DEG, f"the main wall is turned by {n['main_plane_deg']} degrees"),
             (abs(n["main_plane_mm"]) <= MAX_PLANE_MM, f"the main wall is {n['main_plane_mm']} mm off"),
             (n["wall_found_again"] >= MIN_WALL_SHARE, f"only {n['wall_found_again']:.0%} of the wall found again"),
             (n["holds_found_again"] >= MIN_HOLD_SHARE, f"only {n['holds_found_again']:.0%} of the holds' surface found again"),
             (n["tiles"] >= MIN_TILES, f"only {n['tiles']} places to check the position"),
             (n["tiles_alike"] >= MIN_TILE_SHARE, f"only {n['tiles_alike']:.0%} of the checked places look the same"),
             (n["halves_apart_mm"] <= HALVES_MM, f"fits on the two halves of the wall are {n['halves_apart_mm']} mm "
              f"apart (limit {HALVES_MM:.0f})")], numbers)


def match(ref: Reference, surfaces: list[Surface], points, normals) -> tuple[np.ndarray, dict]:
    """(model metres to scan world, numbers), or PlacementRefused. `points` thinned to about CLOUD_CELL."""
    numbers = {}
    M0 = best_start(ref, surfaces, points, numbers)
    pick = np.random.default_rng(0).permutation(len(ref.points))[:MAX_POINTS]
    p, n = ref.points[pick], ref.normals[pick]
    half = left_out_block(ref.facets[0], p)
    Ma, Mb = (icp.match(p[m], n[m], points, normals, M0) for m in (half, ~half))
    M = icp.match(p, n, points, normals, M0)
    numbers.update({"scale": round(parts(M)[0], 5), "halves_apart_mm": halves_apart_mm(ref.facets[0], Ma, Mb),
                    **tile_numbers(ref, M, points), "cloud_cell_mm": CLOUD_CELL * 1000,
                    **shares(ref, M, points), **plane_numbers(ref, M, points)})
    decide(numbers)
    return M, numbers
