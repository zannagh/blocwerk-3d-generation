"""Floor and mats in front of a wall with a kickboard: they lie inside the facets' slabs but are not the wall.

Off unless asked for (--remove-floor): look at the result. It still takes a volume whose top is level with the mat
or slopes down into it at 30 degrees or less, and a level ledge more than MAT_REACH deep and over MAT_AREA.

When in doubt the mat stays: losing a hold or a volume is worse. So only level, upward-facing surface goes, only
below MAT_HEIGHT, only as part of a connected level piece that is large (MAT_AREA) and reaches far from every wall
surface (MAT_REACH), as a mat or the floor does and nothing mounted on a wall does; and never what lies within
KEEP of a wall surface. Without a low kickboard nothing says where the floor is, and nothing is removed.

Apply it to the dense mesh: after cropping to the facets the far part of a mat is gone and cannot vouch for the rest.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

UP = np.array([0.0, 1.0, 0.0])  # the scan world is gravity aligned
MAT_HEIGHT = 0.36  # m above the floor: higher than mats
LEVEL = 0.85  # cosine to straight up
MAT_AREA = 0.25  # m2: far more than the level top of a hold, a rail or a volume
MAT_REACH = 0.45  # m from every wall surface: deeper than anything mounted on a wall
KEEP = 0.04  # m: this close to a wall surface nothing is removed
KICK_HEIGHT, KICK_WIDTH, UPRIGHT, ON_FLOOR = 0.6, 1.0, 0.3, 0.05  # m, m, cosine to up, m: what counts as a kickboard


def corners_of(f) -> np.ndarray:
    return np.array([f.point(a, b) for a in (f.a0, f.a1) for b in (f.b0, f.b1)])


def floor_level(facets) -> float:
    return min(float((corners_of(f) @ UP).min()) for f in facets)


def kickboard(facets):
    """The low upright facet standing on the floor, or None."""
    floor = floor_level(facets)
    for f in facets:
        height = corners_of(f) @ UP - floor
        if abs(f.n @ UP) < UPRIGHT and height.min() < ON_FLOOR and height.max() <= KICK_HEIGHT \
                and f.a1 - f.a0 >= KICK_WIDTH:
            return f
    return None


def wall_distance(points, facets) -> np.ndarray:
    """Distance of each point to the nearest point of any wall surface (the facets' rectangles)."""
    out = np.full(len(points), np.inf)
    for f in facets:
        a, b, n = f.to_abn(points)
        beside_a = np.maximum(np.maximum(f.a0 - a, a - f.a1), 0)
        beside_b = np.maximum(np.maximum(f.b0 - b, b - f.b1), 0)
        out = np.minimum(out, np.sqrt(n * n + beside_a * beside_a + beside_b * beside_b))
    return out


def pieces(triangles) -> np.ndarray:
    """Label per triangle of the connected piece (by shared vertices)."""
    _, local = np.unique(triangles, return_inverse=True)
    t = local.reshape(-1, 3)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]])
    n = int(t.max()) + 1
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1][t[:, 0]]


def floor_triangles(vertices, triangles, facets) -> np.ndarray:
    """Mask of the triangles that are floor or mat (none on a wall without a kickboard)."""
    out = np.zeros(len(triangles), bool)
    if kickboard(facets) is None or not len(triangles):
        return out
    corners = vertices[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    centres = corners.mean(1)
    low = centres @ UP - floor_level(facets) < MAT_HEIGHT
    level = np.nonzero(low & (cross @ UP > LEVEL * np.maximum(length, 1e-12)))[0]
    if not len(level):
        return out
    label = pieces(triangles[level])
    away = wall_distance(centres[level], facets)
    reach = np.zeros(label.max() + 1)
    np.maximum.at(reach, label, away)
    mat = (np.bincount(label, length[level] / 2) > MAT_AREA) & (reach > MAT_REACH)
    out[level[mat[label] & (away > KEEP)]] = True
    return out
