"""Which of the found surfaces are climbing wall: drops floor, mats, clutter and room, keeps what joins the main wall."""

import numpy as np
from scipy.spatial import cKDTree

from .surface import Surface

FLOOR_TILT, UNDERSIDE_TILT, LOW_M = -60.0, 60.0, 0.35
MIN_AREA, MIN_SIDE = 0.12, 0.20
KICK_TILT, KICK_WIDTH, KICK_SUPPORT = 8.0, 1.0, 0.6
MIN_VIEW_SHARE = 0.008
RELIEF = (0.025, 0.6)
FRONT_M = (0.03, 0.5)
JOIN_M, JOIN_LENGTH, JOIN_SHARE = 0.15, 0.35, 0.5
PARALLEL = 0.97


def floor_level(surfaces: list[Surface]) -> float | None:
    """Height of most of the level, upward-facing points (floor and mats)."""
    level = [s.points[:, 1] for s in surfaces if s.n[1] > 0.94]
    return float(np.median(np.concatenate(level))) if level else None


def unwanted(s: Surface, floor: float | None, keyframes: int) -> str | None:
    """Why this surface alone is not climbing wall, or None."""
    top = np.inf if floor is None else float(np.percentile(s.points[:, 1], 99) - floor)
    width, height = s.size()
    if s.tilt < FLOOR_TILT:
        return "floor or mat"
    if s.tilt > UNDERSIDE_TILT and top < LOW_M:
        return "underside near the floor"
    if s.area < MIN_AREA or min(width, height) < MIN_SIDE:
        return "small"
    kickboard = abs(s.tilt) < KICK_TILT and width > KICK_WIDTH and s.support > KICK_SUPPORT
    if top < LOW_M and not kickboard:
        return "low clutter"
    if s.views < MIN_VIEW_SHARE * keyframes:
        return "hardly filmed"
    if s.relief < RELIEF[0]:
        return "no holds"
    return "clutter" if s.relief > RELIEF[1] else None


def stands_before(s: Surface, big: Surface) -> bool:
    """A face in front of a bigger surface that looks the same way: a volume or a leaning mat."""
    if s.n @ big.n < 0.5:
        return False
    a, b, h = big.local(s.points)
    x = big.box()
    inside = (a > x[0]) & (a < x[1]) & (b > x[2]) & (b < x[3])
    return inside.mean() > 0.5 and FRONT_M[0] < np.median(h) < FRONT_M[1]


def joins(s: Surface, other: Surface) -> bool:
    """Whether the two meet along an edge at least half as long as `s`'s longer side."""
    line = np.cross(s.n, other.n)
    if np.linalg.norm(line) < np.sqrt(1 - PARALLEL ** 2):
        return False
    near = s.points[cKDTree(other.points).query(s.points, distance_upper_bound=JOIN_M)[0] < JOIN_M]
    if len(near) < 20:
        return False
    along = np.ptp(near @ line / np.linalg.norm(line))
    return along > max(JOIN_LENGTH, JOIN_SHARE * max(s.size()))


def choose(surfaces: list[Surface], keyframes: int) -> tuple[list[Surface], list[dict]]:
    """Climbing surfaces (main first) and why each other one was left out."""
    floor, kept, left_out = floor_level(surfaces), [], []

    def drop(s, reason):
        left_out.append({"reason": reason, "areaM2": round(s.area, 2), "tiltDeg": round(s.tilt, 1)})
    for s in sorted(surfaces, key=lambda x: -x.area):
        reason = unwanted(s, floor, keyframes)
        if reason is None and any(stands_before(s, big) for big in kept):
            reason = "in front of a bigger surface"
        if reason:
            drop(s, reason)
        else:
            kept.append(s)
    if not kept:
        raise RuntimeError("no climbing surface found in the scan; pass --wall-model or scan the wall again")
    chain, rest = joined(kept)
    for s in rest:
        drop(s, "not joined to the wall")
    return chain, left_out


def joined(kept: list[Surface]) -> tuple[list[Surface], list[Surface]]:
    """The surfaces reachable from the first one over shared edges, and the others."""
    chain, rest, grew = kept[:1], kept[1:], True
    while grew:
        new = [s for s in rest if any(joins(s, c) for c in chain)]
        chain = chain + new
        rest = [s for s in rest if all(s is not x for x in new)]
        grew = bool(new)
    return chain, rest
