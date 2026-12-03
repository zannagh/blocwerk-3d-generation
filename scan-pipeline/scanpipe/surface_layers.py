"""Which mesh surface an orthophoto ray should show, and a stand-in height where the mesh has none.

A ray that starts 40 cm in front of the wall can first meet a mat edge or another sheet, or start
behind one and meet its back. The wall is then the next front face behind it.
"""

import numpy as np
import open3d as o3d
from scipy import ndimage

MAX_LAYERS = 6
FAR = 0.20  # m in front of the facet: only higher surfaces can be a floating sheet
JUMP = 0.06  # m: a step this high at a patch's edge means it is not attached there
FLOATING_SHARE = 0.6  # of a patch's edge


def front_layers(scene, P0, n, h_max: float, depth: float = 0.10):
    """Heights (NaN = none) and normals of up to two front faces per ray, outermost first; back faces
    are skipped. Shapes (2, ...) and (2, ..., 3)."""
    shape = P0.shape[:-1]
    heights = np.full((2, P0[..., 0].size), np.nan, np.float32)
    normals = np.zeros((2, P0[..., 0].size, 3), np.float32)
    base = P0.reshape(-1, 3)
    start = np.full(len(base), h_max)
    found = np.zeros(len(base), int)
    alive = np.arange(len(base))
    for _ in range(MAX_LAYERS):
        if not len(alive):
            break
        o = base[alive] + start[alive, None] * n
        rays = np.concatenate([o, np.broadcast_to(-n, o.shape)], -1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t, nrm = hit["t_hit"].numpy(), hit["primitive_normals"].numpy()
        h = start[alive] - t
        ok = np.isfinite(t) & (h > -depth)
        front = ok & (nrm @ n > -0.05)
        k = alive[front]
        heights[found[k], k], normals[found[k], k] = h[front], nrm[front]
        found[k] += 1
        start[alive[ok]] = h[ok] - 0.002
        alive = alive[ok & (found[alive] < 2)]
    return heights.reshape(2, *shape), normals.reshape(2, *shape, 3)


def floating_patches(height: np.ndarray) -> np.ndarray:
    """Cells of connected patches above FAR whose edge mostly drops off by JUMP or more, or is open.
    A volume is joined to the wall by its sides; a mat edge is not."""
    far = np.nan_to_num(height, nan=-1.0) > FAR
    out = np.zeros(height.shape, bool)
    comp, n = ndimage.label(far)
    for i, box in enumerate(ndimage.find_objects(comp), 1):
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
        mine, h = comp[sl] == i, height[sl]
        inner = ndimage.maximum_filter(np.where(mine, h, -np.inf), 3)
        ring = ndimage.binary_dilation(mine, np.ones((3, 3))) & ~mine
        if not ring.any():
            continue
        drop = ~(inner - h < JUMP)  # NaN (nothing there) counts as a drop
        if drop[ring].mean() >= FLOATING_SHARE:
            out[sl] |= mine
    return out


def fill_heights(height: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Heights with NaN cells bridged from the cells around them (nearest, then smoothed)."""
    missing = np.isnan(height)
    if missing.all():
        return np.zeros(height.shape, np.float32)
    if not missing.any():
        return height.astype(np.float32)
    nearest = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    filled = height[tuple(nearest)]
    smooth = ndimage.gaussian_filter(ndimage.median_filter(filled, 9), sigma)
    return np.where(missing, smooth, height).astype(np.float32)


def pick(heights, normals, floating):
    """(height, normal) of the layer to show: the outermost, or the next one under a floating patch.
    NaN where neither is left."""
    h, nrm = heights[0], normals[0]
    skip = floating & (np.nan_to_num(h, nan=0.0) > FAR)
    below = np.where(np.nan_to_num(heights[1], nan=9.0) <= FAR, heights[1], np.nan)
    return np.where(skip, below, h), np.where(skip[..., None], normals[1], nrm)


class LayerMap:
    """Per facet: floating patches and bridged heights on a coarse grid (`step` output px)."""

    def __init__(self, scene, plane, n, w: int, h: int, h_max: float, step: int = 16):
        self.step = step
        xs, ys = np.meshgrid(np.arange(step // 2, w, step, dtype=float), np.arange(step // 2, h, step, dtype=float))
        heights, normals = front_layers(scene, plane(xs, ys), n, h_max)
        self.floating = ndimage.binary_dilation(floating_patches(heights[0]), iterations=2)
        self.filled = fill_heights(pick(heights, normals, self.floating)[0])

    def at(self, x, y):
        r = np.clip((y // self.step).astype(int), 0, self.filled.shape[0] - 1)
        c = np.clip((x // self.step).astype(int), 0, self.filled.shape[1] - 1)
        coords = [(y + 0.5) / self.step - 0.5, (x + 0.5) / self.step - 0.5]
        return self.floating[r, c], ndimage.map_coordinates(self.filled, coords, order=1, mode="nearest")


def thin_in_front(depth: np.ndarray, width: int, gap: float = 0.25):
    """(thin, behind): cells of things narrower than `width` cells (a rope, a pole) that stand more than `gap` m nearer
    than what is left and right of them, and the distance of that. `depth` is the distance per cell, inf where nothing is hit.
    Upright things only: a horizontal bar or rope stays. Looking up and down as well would also take the
    mat's front edge at the bottom of a panel for a thin thing."""
    d = np.where(np.isfinite(depth), depth, np.nan)
    if np.isnan(d).all():
        return np.zeros(depth.shape, bool), depth
    nearest = ndimage.distance_transform_edt(np.isnan(d), return_distances=False, return_indices=True)
    d = d[tuple(nearest)]
    behind = ndimage.grey_closing(d, size=(1, width), mode="nearest")
    thin = np.isfinite(depth) & (behind - d > gap)
    return ndimage.binary_dilation(thin, np.ones((3, 3))), behind


def cast(scene, origin, d, start=None):
    """(t, normal) of the first hit along unit rays from `origin`, at least `start` away."""
    start = np.zeros(d.shape[:-1]) if start is None else start
    rays = np.concatenate([origin + start[..., None] * d, d], -1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays.reshape(-1, 6)))
    return start + hit["t_hit"].numpy().reshape(d.shape[:-1]), hit["primitive_normals"].numpy().reshape(d.shape)


def cast_past_thin(scene, origin, d, thin, limit, gap: float = 0.25, layers: int = 4):
    """As cast(), but where `thin` is set, hits more than `gap` in front of `limit` (the distance of what
    lies behind) are passed, as long as something is behind them."""
    t, nrm = cast(scene, origin, d)
    for _ in range(layers):
        again = thin & np.isfinite(t) & (t < limit - gap)
        if not again.any():
            break
        t2, n2 = cast(scene, origin, d[again], t[again] + 0.01)
        ok = np.isfinite(t2)
        idx = tuple(i[ok] for i in np.nonzero(again))
        t[idx], nrm[idx] = t2[ok], n2[ok]
        if not ok.any():
            break
    return t, nrm
