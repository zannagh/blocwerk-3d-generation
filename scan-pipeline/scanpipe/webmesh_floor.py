"""Floor and mats in front of the wall: they lie inside the facets' slabs but are not the wall.

Below MAT_HEIGHT above the lowest facet edge (the kickboard's foot) only what is close to a facet's plane is wall:
its plywood and the holds and markers on it. Of that, a large level surface is still a mat that touches the wall;
the upper side of a hold is far smaller.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

UP = np.array([0.0, 1.0, 0.0])  # the scan world is gravity aligned
MAT_HEIGHT = 0.36  # m above the floor: higher than the mats, lower than the main wall's first holds
NEAR_PLANE = 0.09  # m: plywood and holds of a low facet such as a kickboard
LEVEL = 0.8  # cosine to straight up
MAT_AREA = 0.02  # m2: no hold has this much level surface


def floor_level(facets) -> float:
    return min(float(f.point(a, b)[1]) for f in facets for a in (f.a0, f.a1) for b in (f.b0, f.b1))


def on_a_plane(centres, facets, margin: float = 0.06) -> np.ndarray:
    near = np.zeros(len(centres), bool)
    for f in facets:
        a, b, n = f.to_abn(centres)
        near |= (a > f.a0 - margin) & (a < f.a1 + margin) & (b > f.b0 - margin) & (b < f.b1 + margin) & \
                (np.abs(n) < NEAR_PLANE)
    return near


def large_pieces(triangles, areas) -> np.ndarray:
    """True for triangles of connected pieces (by shared vertices) larger than MAT_AREA."""
    if not len(triangles):
        return np.zeros(0, bool)
    _, local = np.unique(triangles, return_inverse=True)
    t = local.reshape(-1, 3)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]])
    n = int(t.max()) + 1
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    label = connected_components(graph, directed=False)[1][t[:, 0]]
    return np.bincount(label, areas)[label] > MAT_AREA


def floor_triangles(vertices, triangles, facets) -> np.ndarray:
    """Mask of the triangles that are floor or mat."""
    corners = vertices[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    centres = corners.mean(1)
    low = centres @ UP - floor_level(facets) < MAT_HEIGHT
    out = low & ~on_a_plane(centres, facets)
    level = np.nonzero(low & ~out & (cross @ UP > LEVEL * np.maximum(length, 1e-12)))[0]
    out[level[large_pieces(triangles[level], length[level] / 2)]] = True
    return out
