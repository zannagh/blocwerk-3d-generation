"""Which facet each triangle of the dense mesh belongs to, for a web mesh of the whole wall."""

import numpy as np

from .webmesh_floor import floor_triangles

MARGIN = 0.02  # m beyond a facet's extent
BEHIND = -0.05
MAIN_FRONT, SIDE_FRONT = 0.40, 0.25  # m in front of the plane; side facets have no volumes, but mats nearby
OWN_PLY = 0.04  # a triangle this close to another facet's plane is that facet's surface, not a main-wall hold
HIGH, FACING = 0.12, 0.3  # a side facet's triangle this far out must face the facet's way (a mat does not)


def distances(centres, normals, facets):
    """Per facet and triangle: |distance to the plane|, inf where the triangle cannot belong to the facet."""
    out = np.full((len(facets), len(centres)), np.inf, np.float32)
    for i, f in enumerate(facets):
        a, b, n = f.to_abn(centres)
        ok = (a > f.a0 - MARGIN) & (a < f.a1 + MARGIN) & (b > f.b0 - MARGIN) & (b < f.b1 + MARGIN)
        ok &= (n > BEHIND) & (n < (MAIN_FRONT if i == 0 else SIDE_FRONT))
        if i:
            ok &= (n < HIGH) | (normals @ f.n > FACING)
        out[i, ok] = np.abs(n[ok])
    return out


def owners(vertices, triangles, facets, floor: bool = False) -> np.ndarray:
    """Facet index per triangle, -1 for none. The main facet (index 0) keeps everything in its slab except what lies
    on another facet's plywood; the rest goes to the nearest facet."""
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    d = distances(corners.mean(1), normals, facets)
    nearest = np.argmin(d, 0)
    best = d[nearest, np.arange(len(triangles))]
    owner = np.where(np.isfinite(best), nearest, -1)
    main = np.isfinite(d[0]) & ~((nearest != 0) & (best < OWN_PLY))
    owner[main] = 0
    if floor:
        owner[floor_triangles(vertices, triangles, facets)] = -1
    return owner


def removed_as_floor(vertices, triangles, facets) -> dict:
    """{facet id: m2} of what the floor filter takes away from each facet."""
    before, after = owners(vertices, triangles, facets), owners(vertices, triangles, facets, floor=True)
    corners = vertices[triangles]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    gone = (before >= 0) & (after < 0)
    return {f.fid: round(float(area[gone & (before == i)].sum()), 2)
            for i, f in enumerate(facets) if (gone & (before == i)).any()}
