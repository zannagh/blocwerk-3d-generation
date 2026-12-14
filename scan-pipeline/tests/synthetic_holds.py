"""A made-up wall model with known holds, and a scan of it with hold relief: 45 degree main wall, kickboard, side wall
and the closing wall opposite it (the two pin the size).

Model frame: x right, y into the wall, z up; millimetres in the document, metres elsewhere. Holds are domes.
"""

import numpy as np
from scanpipe.facets import facets_of
from scanpipe.findfacets.planes import thin
from scanpipe.placing.reference import CLOUD_CELL
from scanpipe.placing.similarity import apply

S45 = np.sqrt(0.5)
FACETS = [
    {"id": "0", "origin": [0, 0, 400], "u": [1, 0, 0], "v": [0, -S45, S45], "extentMm": [0, 5000, 0, 3500]},
    {"id": "1", "origin": [0, 0, 0], "u": [0, 1, 0], "v": [0, 0, 1], "extentMm": [-2500, 0, 0, 3000]},
    {"id": "3", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, 1], "extentMm": [0, 5000, 0, 400]},
    {"id": "7", "origin": [5000, 0, 0], "u": [0, -1, 0], "v": [0, 0, 1], "extentMm": [0, 2500, 0, 3000]},  # faces the side
]
COUNTS = {"0": 110, "1": 22, "3": 8, "7": 14}
GRID = 0.005
MARGIN, APART = 0.15, 0.17


def document() -> dict:
    facets = []
    for f in FACETS:
        e = f["extentMm"]
        n = np.cross(f["u"], f["v"])
        facets.append({"id": f["id"], "origin": f["origin"], "u": f["u"], "v": f["v"], "normal": n.tolist(),
                       "extentMm": {"aMin": e[0], "aMax": e[1], "bMin": e[2], "bMax": e[3]}})
    return {"world": {"referenceFacet": "0", "up": [0, 0, 1]},
            "segments": [{"index": k, "name": f"seg {f['id']}", "facets": [f]} for k, f in enumerate(facets)]}


def place_holds(facet, count, rng) -> np.ndarray:
    """(count, 4): a, b, radius, height in metres, apart from each other and the edges."""
    out = []
    while len(out) < count:
        a, b = rng.uniform(facet.a0 + MARGIN, facet.a1 - MARGIN), rng.uniform(facet.b0 + MARGIN, facet.b1 - MARGIN)
        if all(np.hypot(a - x[0], b - x[1]) > APART for x in out):
            out.append((a, b, rng.uniform(0.03, 0.07), rng.uniform(0.02, 0.05)))
    return np.array(out)


def holds(seed=0) -> dict:
    """{facet id: (n, 4) holds} of the wall."""
    rng = np.random.default_rng(seed)
    return {f.fid: place_holds(f, COUNTS[f.fid], rng) for f in facets_of(document())}


def surface(facet, domes, rng, noise=0.0015) -> np.ndarray:
    """Points of the facet with the domes standing on it, model metres."""
    a = np.arange(facet.a0, facet.a1, GRID)
    b = np.arange(facet.b0, facet.b1, GRID)
    A, B = np.meshgrid(a, b)
    H = np.zeros_like(A)
    for x, y, r, h in domes:
        i0, i1 = np.searchsorted(b, [y - r, y + r])
        j0, j1 = np.searchsorted(a, [x - r, x + r])
        d2 = ((A[i0:i1, j0:j1] - x) ** 2 + (B[i0:i1, j0:j1] - y) ** 2) / r ** 2
        H[i0:i1, j0:j1] = np.maximum(H[i0:i1, j0:j1], h * np.clip(1 - d2, 0, None))
    A, B = A + rng.uniform(-GRID / 2, GRID / 2, A.shape), B + rng.uniform(-GRID / 2, GRID / 2, B.shape)
    return facet.point(A.ravel(), B.ravel()) + (H.ravel() + rng.normal(0, noise, H.size))[:, None] * facet.n


def scan(T: np.ndarray, wall: dict, seed=1, unseen=(), partly=None):
    """(dense points, thinned points, their normals) of the wall placed in the room by T; `unseen` facets left out.
    `partly`: {facet id: the share of its height, from the bottom, that the scan saw}."""
    rng = np.random.default_rng(seed)
    pts, nrm = [], []
    for f in [f for f in facets_of(document()) if f.fid not in unseen]:
        p = surface(f, wall[f.fid], rng)
        if partly and f.fid in partly:
            p = p[(p - f.origin) @ f.v < f.b0 + partly[f.fid] * (f.b1 - f.b0)]
        pts.append(p)
        nrm.append(np.repeat(f.n[None], len(p), 0))
    p, n = np.concatenate(pts), np.concatenate(nrm)
    R = T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3]))
    world, normals = apply(T, p), n @ R.T
    return (world, *thin(world, normals, CLOUD_CELL))


def known(wall: dict, noise_mm=2.0, seed=2, drop=0.1) -> dict:
    """The server's known holds: the true centres with curation noise, a share of them missing."""
    rng = np.random.default_rng(seed)
    items = []
    for fid, h in wall.items():
        for k, (a, b, r, _) in enumerate(h):
            if rng.random() < drop:
                continue
            a, b = (np.array([a, b]) + rng.normal(0, noise_mm / 1000, 2)) * 1000
            items.append({"id": f"{fid}-{k}", "facet": fid, "aMm": a, "bMm": b, "widthMm": 2000 * r,
                          "heightMm": 2000 * r})
    return {"schema": "blocwerk-known-holds/1", "generation": 8, "items": items}
