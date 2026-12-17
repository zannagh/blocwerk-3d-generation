"""Which of the found surfaces are climbing wall: `kept` (main first), `unsure` (could be wall: a person decides) and
`left_out` (floor, mats, clutter, small things)."""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .folds import PLAIN_FOLD_DEG
from .surface import Surface

FLOOR_TILT, UNDERSIDE_TILT, LOW_M = -60.0, 60.0, 0.35
MIN_AREA, MIN_SIDE = 0.12, 0.20
KICK_TILT, KICK_WIDTH, KICK_SUPPORT = 8.0, 1.0, 0.6
MIN_VIEW_SHARE = 0.008
RELIEF = (0.025, 0.6)
FRONT_M, VOLUME_M2 = (0.03, 0.5), 1.0  # a bigger face in front of the wall may be a stepped-out panel
UNSURE_M2 = 0.5
JOIN_M, JOIN_LENGTH, JOIN_SHARE = 0.15, 0.35, 0.5
SAME_PLANE_DEG, SAME_PLANE_M, GAP_M = 3.0, 0.03, 0.40  # panels of one plane may have a gap between them
MIN_JOINED_RELIEF = 0.06  # a surface joined to the wall needs this much hold relief (the walls of a home wall: 0.08 to 0.47)
RIVAL = 0.5  # a second candidate for the main wall with this share of the best one's score is too close to call
CLOSE_M = 0.05  # a surface joined across a wider gap is unsure, whatever its holds
ACROSS, BEYOND = "joined across a gap of more than 5 cm", "beyond the main wall's holds: may be a room wall"
PLAIN = "plain wall or ceiling at the climbing wall's edge"  # no hold relief and joined to the wall: not climbing wall
PLAIN_CANDIDATES = ("no holds", "few holds", ACROSS, BEYOND)
DOUBTFUL = ("hardly filmed", "no holds", "in front of a bigger surface", "not joined to the wall", "few holds", ACROSS,
            BEYOND)


@dataclass
class Choice:
    kept: list[Surface]
    unsure: list[tuple[Surface, str]] = field(default_factory=list)
    left_out: list[dict] = field(default_factory=list)
    beside: list[Surface] = field(default_factory=list)  # plain surfaces the wall ends at (PLAIN)

    def drop(self, s: Surface, reason: str):
        limit = VOLUME_M2 if reason.startswith("in front") else UNSURE_M2
        if reason in DOUBTFUL and s.area >= limit:
            self.unsure.append((s, reason))
        else:
            self.left_out.append({"reason": reason, "areaM2": round(s.area, 2), "tiltDeg": round(s.tilt, 1)})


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
    if s.relief > RELIEF[1]:
        return "clutter"
    if s.views < MIN_VIEW_SHARE * keyframes:
        return "hardly filmed"
    return "no holds" if s.relief < RELIEF[0] else None


def score(s: Surface, keyframes: int) -> float:
    """How much this looks like the main wall: size, holds and how much it was filmed."""
    return s.area * min(s.relief, 0.5) * s.views / max(keyframes, 1)


def stands_before(s: Surface, big: Surface) -> bool:
    """A face in front of a bigger surface that looks the same way: a volume, a leaning mat or a stepped-out panel."""
    if s.n @ big.n < 0.5:
        return False
    a, b, h = big.local(s.points)
    x = big.box()
    inside = (a > x[0]) & (a < x[1]) & (b > x[2]) & (b < x[3])
    return inside.mean() > 0.5 and FRONT_M[0] < np.median(h) < FRONT_M[1]


def same_plane(s: Surface, other: Surface) -> bool:
    """Nearly parallel and level with each other where they come closest (a small fold between long panels)."""
    if s.n @ other.n < np.cos(np.radians(SAME_PLANE_DEG)):
        return False
    d, _ = cKDTree(other.points).query(s.points)
    closest = s.points[d <= np.percentile(d, 2)]
    return bool(abs(np.median(other.local(closest)[2])) < SAME_PLANE_M)


def gap_m(s: Surface, other: Surface) -> float:
    """Narrowest gap between the two (a few points' worth, so one stray point does not close it)."""
    d, _ = cKDTree(other.points).query(s.points, k=1)
    return float(np.partition(d, 4)[4]) if len(d) > 4 else float(d.max())


def joins(s: Surface, other: Surface) -> bool:
    """Whether the two meet along an edge at least half as long as `s`'s longer side. Parallel surfaces in different
    planes do not meet; panels of one plane may have a gap."""
    parallel = s.n @ other.n > np.cos(np.radians(SAME_PLANE_DEG))
    if parallel and not same_plane(s, other):
        return False
    reach = GAP_M if parallel else JOIN_M
    near = s.points[cKDTree(other.points).query(s.points, distance_upper_bound=reach)[0] < reach]
    if len(near) < 20:
        return False
    d = near - near.mean(0)
    along = d @ np.linalg.svd(d, full_matrices=False)[2][0]
    length = np.ptp(np.percentile(along, [1, 99]))
    return bool(length > max(JOIN_LENGTH, JOIN_SHARE * max(s.size())))


def choose(surfaces: list[Surface], keyframes: int, split=None) -> Choice:
    """Raises when there is no climbing surface or two unconnected ones could both be the main wall. `split(main)`
    may return (main, parts beyond its holds); those parts are unsure."""
    floor, out, fit = floor_level(surfaces), Choice([]), []
    for s in surfaces:
        reason = unwanted(s, floor, keyframes)
        if reason:
            out.drop(s, reason)
        else:
            fit.append(s)
    if not fit:
        raise RuntimeError("no climbing surface found in the scan; pass --wall-model or scan the wall again")
    main = max(fit, key=lambda s: score(s, keyframes))
    parts = split(main) if split else None
    if parts:
        fit = [parts[0] if s is main else s for s in fit]
        main = parts[0]
        for s in parts[1]:
            out.drop(s, BEYOND)
    ordered = [main] + sorted((s for s in fit if s is not main), key=lambda s: -s.area)
    good = []
    for s in ordered:
        if any(stands_before(s, big) for big in good):
            out.drop(s, "in front of a bigger surface")
        else:
            good.append(s)
    holds = [s for s in good if s is main or s.relief >= MIN_JOINED_RELIEF]
    out.kept, rest = joined(holds)
    across = [s for s in rest if any(joins(s, k) for k in out.kept)]
    refuse_rivals(main, [s for s in rest if not any(s is x for x in across)], keyframes)
    for s in rest:
        out.drop(s, ACROSS if any(s is x for x in across) else "not joined to the wall")
    for s in good:
        if not any(s is h for h in holds):
            out.drop(s, "few holds" if any(joins(s, k) for k in out.kept) else "not joined to the wall")
    return out


def set_beside(out: Choice, relief) -> Choice:
    """Unsure surfaces joined to the wall that have no hold relief of their own (`relief(s)`: with the kept surfaces'
    points left out, as a wall's edge stands in front of the room wall it meets) are plain: where the wall ends. Only a
    surface that folds away from the wall it joins by PLAIN_FOLD_DEG or more can be plain: a bare part of the wall's own
    plane, or one at a shallow fold (a bare top above the holds), may still be climbing wall: a person is asked."""
    for s, why in list(out.unsure):
        if why in PLAIN_CANDIDATES and any(folds_from(s, k) for k in out.kept) and relief(s) < RELIEF[0]:
            out.unsure = [x for x in out.unsure if x[0] is not s]
            out.beside.append(s)
            out.drop(s, PLAIN)
    return out


def folds_from(s: Surface, wall: Surface) -> bool:
    """`s` joins `wall` and folds away from it by at least PLAIN_FOLD_DEG."""
    return abs(s.n @ wall.n) < np.cos(np.radians(PLAIN_FOLD_DEG)) and (joins(s, wall) or joins(wall, s))


def refuse_rivals(main: Surface, rest: list[Surface], keyframes: int):
    for s in rest:
        if score(s, keyframes) > RIVAL * score(main, keyframes):
            raise RuntimeError(f"two separate surfaces could be the main wall ({main.area:.1f} and {s.area:.1f} m2); "
                               "scan one wall at a time or pass --wall-model")


def joined(good: list[Surface]) -> tuple[list[Surface], list[Surface]]:
    """The surfaces reachable from the first one over shared edges with at most CLOSE_M gap, and the others."""
    chain, rest, grew = good[:1], good[1:], True
    while grew:
        new = [s for s in rest if any(joins(s, c) and gap_m(s, c) <= CLOSE_M for c in chain)]
        chain = chain + new
        rest = [s for s in rest if all(s is not x for x in new)]
        grew = bool(new)
    return chain, rest
