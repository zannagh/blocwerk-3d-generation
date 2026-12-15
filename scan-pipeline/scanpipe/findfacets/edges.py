"""What ends each kept surface's outline, edge by edge: a fold into another wall surface, a plain surface (room wall,
ceiling, floor), a depth jump (filmed past the edge and the surface is not there: the wall stops) or the end of the scan
(nobody filmed past the edge: the wall may go on, a person is asked)."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .surface import Surface

FOLD, PLAIN, JUMP, SCAN_END = "fold", "plainSurface", "depthJump", "coverageEnd"
NEAR_PAST_M, NEAR_M = 0.06, 0.10  # a neighbour this near a point just past the edge is what the edge meets
PAST_M = 0.10  # how far past the edge must have been filmed for the surface to stop there
STEP_M = 0.10  # between probes along an edge
HALF_VIEW_DEG, MAX_VIEW_M, MIN_SEEN = 28.0, 3.0, 2  # a keyframe sees about this far off its axis (the narrow side)


def to_world(s: Surface, ab: np.ndarray) -> np.ndarray:
    return s.c + ab[:, :1] * s.u + ab[:, 1:] * s.v


def probes(poly: np.ndarray):
    """Per edge of the convex outline: its ends, points along it and its outward in-plane normal."""
    centre = poly.mean(0)
    for i in range(len(poly)):
        e0, e1 = poly[i], poly[(i + 1) % len(poly)]
        d = e1 - e0
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            continue
        out = np.array([d[1], -d[0]]) / length
        out = out if (e0 - centre) @ out > 0 else -out
        t = np.linspace(0, 1, max(2, int(length / STEP_M)) + 2)[1:-1]
        yield e0, e1, e0 + t[:, None] * d, out


def seen(s: Surface, x: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """How many keyframes in front of the surface had each point near the middle of their view."""
    centre, look = c2w[:, :3, 3], -c2w[:, :3, 2]
    d = x[:, None, :] - centre[None]
    dist = np.linalg.norm(d, axis=2)
    cos = np.einsum("kfj,fj->kf", d, look) / np.maximum(dist, 1e-9)
    front = (centre - s.c) @ s.n > 0
    return ((dist < MAX_VIEW_M) & (cos > np.cos(np.radians(HALF_VIEW_DEG))) & front[None]).sum(1)


def classify(s: Surface, wall: list[Surface], plain: list[Surface], c2w: np.ndarray) -> list[dict]:
    """[{"from", "to" (in-plane), "kind", "neighbour" (a surface of `wall`, or None)}] for `s`'s outline.
    `wall`: the other kept and the unsure surfaces; `plain`: room walls, ceiling, floor and mats."""
    trees = [(o, FOLD, cKDTree(o.points)) for o in wall] + [(None, PLAIN, cKDTree(o.points)) for o in plain]
    edges = []
    for e0, e1, along, out in probes(s.polygon):
        near = to_world(s, along + NEAR_PAST_M * out)
        filmed = seen(s, to_world(s, along + PAST_M * out), c2w) >= MIN_SEEN
        votes = [JUMP if f else SCAN_END for f in filmed]
        hit = np.zeros(len(along), bool)
        for k, (o, kind, tree) in enumerate(trees):
            close = (tree.query(near, distance_upper_bound=NEAR_M)[0] < NEAR_M) & ~hit
            for j in np.flatnonzero(close):
                votes[j] = k
            hit |= close
        winner = Counter(votes).most_common(1)[0][0]
        kind, neighbour = (trees[winner][1], trees[winner][0]) if isinstance(winner, int) else (winner, None)
        edges.append({"from": e0, "to": e1, "kind": kind, "neighbour": neighbour})
    return edges


def scan_ends_m(s: Surface) -> float:
    """Length of the outline where the scan stops."""
    return sum(float(np.linalg.norm(e["to"] - e["from"])) for e in s.edges if e["kind"] == SCAN_END)
