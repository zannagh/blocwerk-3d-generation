"""Orthophoto pass 1: which views to use where, and per-view exposure gains.

The facet is cut into cells (CELL output px). For every cell and view: effective resolution at
2x2 sample points on the surface (height from the dense mesh), zero where the point is outside
the image, too oblique (>72 degrees) or occluded. Each cell keeps its TOP_K views by score. Labels
are smoothed (a neighbour's view wins when it scores at least SMOOTH of the best), which pushes
seams away from the cell grid's noise. Gains: log-luminance differences between a cell's top
views, solved in the least-squares sense with a weak pull to 1.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

from .surface_layers import LayerMap, front_layers, pick

CELL = 32
TOP_K = 12
PARTIAL = 0.25  # weight of a view that sees only 1 or 2 of a cell's 4 sample points
FRONTAL = 4  # power of the incidence cosine where the surface is rough: a hold the mesh lacks shifts least head-on
FILL_CELLS = 10  # an empty cell borrows the views of a cell at most this far away
SMOOTH = 0.85
MAX_INCIDENCE = 72.0


@dataclass
class FacetGrid:
    facet: object
    g: float
    w: int
    h: int
    scene: object
    flat: bool = False
    h_max: float = 0.40
    layers: object = None  # LayerMap, built on first use
    last_rough: object = None  # where the last surface() call had no mesh or an inner layer only
    last_hit: object = None  # hit mask of the last surface() call (height maps)

    def plane(self, x, y):
        f = self.facet
        a = f.a0 + (x + 0.5) * self.g
        b = f.b1 - (y + 0.5) * self.g
        return f.origin + a[..., None] * f.u + b[..., None] * f.v

    def surface(self, x, y):
        """World points and normals of the surface over output pixels (x, y), plus height (m)."""
        P0 = self.plane(x, y)
        n = self.facet.n
        if self.flat:
            return P0, np.broadcast_to(n, P0.shape).copy(), np.zeros(P0.shape[:-1], np.float32)
        if self.layers is None:
            self.layers = LayerMap(self.scene, self.plane, n, self.w, self.h, self.h_max)
        floating, bridged = self.layers.at(x, y)
        height, nrm = pick(*front_layers(self.scene, P0, n, self.h_max), floating)
        ok = np.isfinite(height)
        self.last_hit = ok
        self.last_rough = floating | ~ok
        height = np.where(ok, height, bridged).astype(np.float32)
        nrm = np.where(ok[..., None], nrm, n)
        return P0 + height[..., None] * n, nrm, height


def make_grid(facet, g, scene, flat=False) -> FacetGrid:
    return FacetGrid(facet, g, int(np.ceil((facet.a1 - facet.a0) / g - 1e-6)), int(np.ceil((facet.b1 - facet.b0) / g - 1e-6)),
                     scene, flat)


def cell_samples(grid: FacetGrid):
    cw, ch = int(np.ceil(grid.w / CELL)), int(np.ceil(grid.h / CELL))
    offs = np.array([CELL * 0.25, CELL * 0.75])
    xs = (np.arange(cw)[:, None] * CELL + offs).ravel()
    ys = (np.arange(ch)[:, None] * CELL + offs).ravel()
    X, nrm, _ = grid.surface(*np.meshgrid(xs, ys))
    return X, nrm, getattr(grid, "last_rough", None), (ch, cw)


def view_scores(views, depth, j, X, nrm, shape, margin=24, ref_centre=None, rough=None):
    u, v, z, dist = views.project(j, X)
    W, H = views.size
    to_cam = views.c2w[j, :3, 3] - X
    cos = np.einsum("...i,...i->...", to_cam, nrm) / np.maximum(dist, 1e-6)
    ok = (z > 0.15) & (u > margin) & (u < W - margin) & (v > margin) & (v < H - margin) & \
         (cos > np.cos(np.radians(MAX_INCIDENCE)))
    if not ok.any():
        return None
    ok[ok] = depth.visible(j, u[ok], v[ok], dist[ok], z[ok])
    eff = np.where(ok, views.effective(j, dist, cos), 0.0)
    if rough is not None:
        eff = np.where(rough, eff * np.clip(cos, 0, 1) ** FRONTAL, eff)
    if ref_centre is not None:  # perspective renders: prefer real views from the virtual camera's direction
        a = X - ref_centre
        cos_dir = np.einsum("...i,...i->...", a, -to_cam) / np.maximum(np.linalg.norm(a, axis=-1) * dist, 1e-9)
        eff = eff * np.clip(cos_dir, 0, 1) ** 2
    ch, cw = shape
    e = eff.reshape(ch, 2, cw, 2)
    k = ok.reshape(ch, 2, cw, 2).sum((1, 3))
    score = e.sum((1, 3)) / np.maximum(k, 1) * np.where(k >= 3, 1.0, PARTIAL)
    return np.where(k >= 1, score, 0.0).ravel(), u, v, ok


def candidate_views(views, facet, max_dist=4.0):
    centre = facet.point((facet.a0 + facet.a1) / 2, (facet.b0 + facet.b1) / 2)
    reach = np.hypot(facet.a1 - facet.a0, facet.b1 - facet.b0) / 2 + max_dist
    near = np.linalg.norm(views.c2w[:, :3, 3] - centre, axis=1) < reach
    facing = (views.c2w[:, :3, 2] @ facet.n) > np.cos(np.radians(80))
    return np.nonzero(near & facing)[0]


def label(views, depth, grid, candidates=None):
    X, nrm, rough, shape = cell_samples(grid)
    n = shape[0] * shape[1]
    topv = np.full((n, TOP_K), -1, int)
    tops = np.zeros((n, TOP_K))
    for j in candidate_views(views, grid.facet) if candidates is None else candidates:
        r = view_scores(views, depth, j, X, nrm, shape, ref_centre=getattr(grid, "ref_centre", None), rough=rough)
        if r is None or not (r[0] > 0).any():
            continue
        s = r[0]
        upd = s > tops[:, -1]
        cs = np.concatenate([tops[upd], s[upd, None]], 1)
        cv = np.concatenate([topv[upd], np.full((upd.sum(), 1), j)], 1)
        order = np.argsort(-cs, axis=1)[:, :TOP_K]
        tops[upd] = np.take_along_axis(cs, order, 1)
        topv[upd] = np.take_along_axis(cv, order, 1)
    smooth(topv, tops, shape)
    return topv.reshape(*shape, TOP_K), tops.reshape(*shape, TOP_K), (X, nrm)


def fill_empty_cells(topv: np.ndarray, reach: float = FILL_CELLS) -> np.ndarray:
    """Cells without any scored view take the view order of the nearest cell that has one (at most
    `reach` cells away); render() then still checks visibility per pixel and falls back if needed."""
    from scipy.ndimage import distance_transform_edt
    empty = topv[..., 0] < 0
    if not empty.any() or empty.all():
        return topv
    dist, (iy, ix) = distance_transform_edt(empty, return_indices=True)
    return np.where((dist <= reach)[..., None], topv[iy, ix], topv)


def smooth(topv, tops, shape, iters=4):
    ch, cw = shape
    for _ in range(iters):
        lab = topv[:, 0].reshape(ch, cw)
        for idx in np.nonzero(tops[:, 0] > 0)[0]:
            r, c = divmod(idx, cw)
            neigh = [lab[rr, cc] for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                     if 0 <= rr < ch and 0 <= cc < cw and lab[rr, cc] >= 0]
            if not neigh or neigh.count(topv[idx, 0]) >= 2:
                continue
            best = tops[idx, 0]
            for cand in sorted(set(neigh), key=neigh.count, reverse=True):
                k = np.nonzero(topv[idx] == cand)[0]
                if len(k) and tops[idx, k[0]] >= SMOOTH * best:
                    order = [k[0]] + [i for i in range(TOP_K) if i != k[0]]
                    topv[idx], tops[idx] = topv[idx, order], tops[idx, order]
                    break


def gains(views, depth, grid, topv, samples, images_small, reduce=8, top=3):
    """Per-view multiplicative gain (dict view -> gain) from overlapping cell luminance."""
    X, nrm = samples
    ch, cw = topv.shape[:2]
    lum = {}
    used = np.unique(topv[..., :top])
    for j in used[used >= 0]:
        u, v, z, dist = views.project(j, X)
        W, H = views.size
        ok = (z > 0.15) & (u > 0) & (u < W - 1) & (v > 0) & (v < H - 1)
        ok[ok] = depth.visible(j, u[ok], v[ok], dist[ok], z[ok])
        img = cv2.cvtColor(images_small.get(j), cv2.COLOR_BGR2GRAY).astype(np.float32)
        m = cv2.remap(img, (u / reduce).astype(np.float32), (v / reduce).astype(np.float32), cv2.INTER_LINEAR,
                      borderValue=-1)
        m, ok = m.reshape(ch, 2, cw, 2), ok.reshape(ch, 2, cw, 2)
        n = ok.sum((1, 3))
        # only cells where all 4 samples are in frame and unoccluded count (else -1: skipped below)
        lum[j] = np.where(n == 4, (m * ok).sum((1, 3)) / np.maximum(n, 1), -1.0)
    rows, cols, vals, rhs = [], [], [], []
    index = {j: i for i, j in enumerate(lum)}
    eq = 0
    for r in range(ch):
        for c in range(cw):
            vs = [j for j in topv[r, c, :top] if j >= 0 and lum[j][r, c] > 8 and lum[j][r, c] < 245]
            for a in range(len(vs)):
                for b in range(a + 1, len(vs)):
                    rows += [eq, eq]
                    cols += [index[vs[a]], index[vs[b]]]
                    vals += [1.0, -1.0]
                    rhs.append(np.log(lum[vs[b]][r, c] / lum[vs[a]][r, c]))
                    eq += 1
    if eq == 0:
        return {int(j): 1.0 for j in lum}
    n = len(index)
    A = coo_matrix((vals + [0.1] * n, (rows + list(range(eq, eq + n)), cols + list(range(n)))), shape=(eq + n, n))
    g = lsqr(A.tocsr(), np.array(rhs + [0.0] * n))[0]
    return {int(j): float(np.exp(g[i])) for j, i in index.items()}
