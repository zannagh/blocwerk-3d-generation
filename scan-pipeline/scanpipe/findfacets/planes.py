"""Planes in a point cloud with normals: RANSAC with local hypotheses, robust refit, biggest connected part."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .surface import Surface, axes

TOL = 0.015  # m to the plane
FACING = np.cos(np.radians(20.0))
MIN_POINTS = 100
CELL = 0.06
HYPOTHESES, SCORED = 400, 20000
LAYER_DEG, LAYER_M, EDGE = 5.0, 0.06, 0.10  # hold layers: parallel within LAYER_M of a bigger plane, inside its extent


def thin(points: np.ndarray, normals: np.ndarray, cell: float = 0.02):
    """One averaged point per cell; cells with contradicting normals are dropped."""
    key = np.floor(points / cell).astype(np.int64)
    _, inv, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()

    def mean(x):
        return np.stack([np.bincount(inv, x[:, j]) for j in range(3)], 1) / count[:, None]
    p, n = mean(points), mean(normals)
    length = np.linalg.norm(n, axis=1)
    ok = length > 0.5
    return p[ok], n[ok] / length[ok, None]


def refit(points, c, n, tol, iters: int = 12):
    """Tukey-weighted plane fit; keeps the normal's direction."""
    for _ in range(iters):
        r = (points - c) @ n
        s = np.abs(r) < 2 * tol
        if s.sum() < 10:
            break
        w = (1 - (r[s] / (2 * tol)) ** 2) ** 2
        q = points[s]
        c = (q * w[:, None]).sum(0) / w.sum()
        m = np.linalg.svd((q - c) * np.sqrt(w)[:, None], full_matrices=False)[2][2]
        n = m if m @ n > 0 else -m
    return c, n


def biggest_part(points, c, n) -> np.ndarray:
    """Mask of the points in the largest connected patch of the plane."""
    u, v = axes(n)
    ab = np.stack([(points - c) @ u, (points - c) @ v], 1)
    k = np.floor((ab - ab.min(0)) / CELL).astype(int) + 1
    grid = np.zeros(k.max(0) + 2, np.uint8)
    grid[k[:, 0], k[:, 1]] = 1
    label = cv2.connectedComponents(grid, connectivity=8)[1][k[:, 0], k[:, 1]]
    return label == np.bincount(label).argmax()


def hypothesis(p, n, free, tree, rng):
    """The best-supported plane through a random 25 cm neighbourhood of free points."""
    idx = np.flatnonzero(free)
    s = rng.choice(idx, min(SCORED, len(idx)), replace=False)
    best, plane = 0, None
    for j in rng.choice(idx, HYPOTHESES):
        nb = np.array(tree.query_ball_point(p[j], 0.25))
        nb = nb[free[nb] & (n[nb] @ n[j] > 0.9)]
        if len(nb) < 20:
            continue
        c = p[nb].mean(0)
        m = np.linalg.svd(p[nb] - c, full_matrices=False)[2][2]
        m = m if m @ n[j] > 0 else -m
        count = int(((np.abs((p[s] - c) @ m) < TOL) & (n[s] @ m > FACING)).sum())
        if count > best:
            best, plane = count, (c, m)
    return plane


def find(p: np.ndarray, n: np.ndarray, limit: int = 60, seed: int = 0) -> list[tuple]:
    """[(c, n, point indices)], roughly biggest first."""
    rng, tree = np.random.default_rng(seed), cKDTree(p)
    free, out, misses = np.ones(len(p), bool), [], 0
    while len(out) < limit and misses < 25 and free.sum() > MIN_POINTS:
        plane = hypothesis(p, n, free, tree, rng)
        if plane is None:
            break
        near = free & (n @ plane[1] > FACING)
        c, m = refit(p[near], *plane, TOL)
        on = np.flatnonzero(near & (np.abs((p - c) @ m) < TOL) & (n @ m > FACING))
        if len(on):
            part = on[biggest_part(p[on], c, m)]
        if len(on) == 0 or len(part) < MIN_POINTS:
            free[on] = False
            misses += 1
            if len(on) == 0:
                break
            continue
        out.append((*refit(p[part], c, m, TOL / 2), part))
        free[part] = False
    return out


def is_layer(p, big, c, n, idx) -> bool:
    """A parallel patch close to a bigger plane and inside its extent: the same surface (holds, knots, sheet joints)."""
    bc, bn, bidx = big
    if n @ bn < np.cos(np.radians(LAYER_DEG)) or abs(np.median((p[idx] - bc) @ bn)) > LAYER_M:
        return False
    ok = np.ones(len(idx), bool)
    for w in axes(bn):
        lo, hi = np.percentile((p[bidx] - bc) @ w, [1, 99])
        x = (p[idx] - bc) @ w
        ok &= (x > lo - EDGE) & (x < hi + EDGE)
    return ok.mean() > 0.7


def merge(p: np.ndarray, found: list[tuple]) -> list[Surface]:
    """Planes with their hold layers joined; the plane itself stays the biggest member's."""
    groups = []
    for c, n, idx in sorted(found, key=lambda x: -len(x[2])):
        home = next((g for g in groups if is_layer(p, g[0], c, n, idx)), None)
        if home is None:
            groups.append([(c, n, idx)])
        else:
            home.append((c, n, idx))
    return [Surface.of(g[0][0], g[0][1], p[np.concatenate([m[2] for m in g])]) for g in groups]
