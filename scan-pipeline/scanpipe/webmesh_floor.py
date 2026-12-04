"""Floor and mats in front of a low kickboard: they lie inside the facets' slabs but are not the wall.

Only a wall with a kickboard standing on the floor is filtered, and only the zone in front of it, below MAT_HEIGHT
and below the lower edge of what overhangs it; without one nothing says where the floor is, and volumes near the
ground must not vanish. In that zone only what is close to a facet's plane is wall: its plywood and the holds and
markers on it. Of that, a large level surface is still a mat that touches the wall; the upper side of a hold is far
smaller.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

UP = np.array([0.0, 1.0, 0.0])  # the scan world is gravity aligned
MAT_HEIGHT = 0.36  # m above the floor: higher than the mats, lower than the main wall's first holds
NEAR_PLANE = 0.09  # m: plywood and holds of a low facet such as a kickboard
LEVEL = 0.8  # cosine to straight up
MAT_AREA = 0.02  # m2: no hold has this much level surface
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


def band_height(facets, kick) -> float:
    """Up to where the zone reaches: MAT_HEIGHT, but not above the lower edge of a wall that overhangs the zone."""
    floor = floor_level(facets)
    edges = [float((corners_of(f) @ UP).min()) - floor for f in facets if f.n @ UP < -UPRIGHT]  # overhanging
    return min([MAT_HEIGHT] + [h for h in edges if h > 2 * ON_FLOOR])


def in_zone(centres, facets, kick) -> np.ndarray:
    a, _, n = kick.to_abn(centres)
    low = centres @ UP - floor_level(facets) < band_height(facets, kick)
    return low & (a > kick.a0) & (a < kick.a1) & (n > -NEAR_PLANE)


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
    """Mask of the triangles that are floor or mat (none on a wall without a kickboard)."""
    kick = kickboard(facets)
    if kick is None:
        return np.zeros(len(triangles), bool)
    corners = vertices[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    centres = corners.mean(1)
    low = in_zone(centres, facets, kick)
    out = low & ~on_a_plane(centres, facets)
    level = np.nonzero(low & ~out & (cross @ UP > LEVEL * np.maximum(length, 1e-12)))[0]
    out[level[large_pieces(triangles[level], length[level] / 2)]] = True
    return out
