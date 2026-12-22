"""The wall's facets rendered from a photo's camera out of the keyframes, preferring views from the photo's
direction, with a record per pixel block of how good the data is."""

import cv2
import numpy as np

from .ortho_labels import CELL, gains, label
from .ortho_render import PAD, TILE, fill_small_holes
from .ortho_views import ImageCache
from .panels import facet_index
from .viewer_grid import photo_grid
from .viewer_sampling import blend, tile_views

CANDIDATES = 7  # ranked keyframes tried per cell
BLOCK = 4  # quality is stored per BLOCK x BLOCK px


def view_choice(cam, views, depth, model_facets, M):
    """(model facet per pixel at the photo's size, 255 = none, ranked views per cell of the 2x grid, exposure gains)."""
    face = facet_index(photo_grid(cam, depth.scene, 1.0), model_facets, M)
    half = photo_grid(cam, depth.scene, 2.0)
    topv, _, samples = label(views, depth, half, candidates=np.arange(len(views.frames)))
    gain = gains(views, depth, half, topv, samples, ImageCache(views, 2000, reduce=8))
    near = cv2.dilate((face != 255).astype(np.uint8), np.ones((33, 33)))
    cells = cv2.resize(near, topv.shape[1::-1], interpolation=cv2.INTER_AREA) > 0
    topv[~cells] = -1
    return face, topv, gain


def resolution_ratio(views, cam, label_, X, nrm):
    """Keyframe px per mm over the photo's at every pixel (0 = no keyframe)."""
    out = np.zeros(label_.shape, np.float32)
    to_photo = cam.centre - X
    d = np.linalg.norm(to_photo, axis=-1)
    cos = np.abs(np.einsum("...i,...i->...", to_photo, nrm)) / np.maximum(d, 1e-6)
    photo = cam.f / (d * 1000) * np.sqrt(np.clip(cos, 0.05, 1))
    for j in np.unique(label_[label_ >= 0]):
        sel = label_ == j
        to = views.c2w[j, :3, 3] - X[sel]
        dist = np.linalg.norm(to, axis=-1)
        facing = np.einsum("ij,ij->i", to, nrm[sel]) / np.maximum(dist, 1e-6)
        out[sel] = views.effective(j, dist, facing) / photo[sel]
    return out


def quality(views, cam, label_, fallback, filled, X, nrm):
    """(share of good pixels as uint8, resolution ratio * 32) per block."""
    good = np.where((label_ >= 0) & ~fallback & ~filled, 255, 0).astype(np.uint8)
    step = slice(BLOCK // 2, None, BLOCK)
    ratio = resolution_ratio(views, cam, label_[step, step], X[step, step], nrm[step, step])
    small = cv2.resize(good, (good.shape[1] // BLOCK, good.shape[0] // BLOCK), interpolation=cv2.INTER_AREA)
    return small, np.clip(np.nan_to_num(ratio) * 32, 0, 255).astype(np.uint8)


def render_tile(grid, views, depth, cache, order, gain, x0, y0):
    """(image, quality) of one tile, None where no cell has a view."""
    ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
    ys, xs = np.mgrid[ya:min(y0 + TILE + PAD, grid.h), xa:min(x0 + TILE + PAD, grid.w)]
    cells = order[ys // CELL, xs // CELL]
    if (cells[..., 0] < 0).all():
        return None
    X, nrm, _ = grid.surface(xs.astype(float), ys.astype(float))
    label_, fallback, samples = tile_views(views, depth, cache, X, nrm, cells[..., :CANDIDATES], gain)
    img, filled = fill_small_holes(blend(label_, samples), label_, grid.g)
    core = (slice(y0 - ya, y0 - ya + min(TILE, grid.h - y0)), slice(x0 - xa, x0 - xa + min(TILE, grid.w - x0)))
    return img[core], quality(views, grid.cam, label_[core], fallback[core], filled[core], X[core], nrm[core])


def render(cam, scale: int, views, depth, cache, topv, gain):
    """(BGR image, good share per block, resolution ratio * 32 per block) at `scale` (2 or 4)."""
    grid = photo_grid(cam, depth.scene, float(scale))
    order = np.repeat(np.repeat(topv, scale // 2, 0), scale // 2, 1)[:-(-grid.h // CELL), :-(-grid.w // CELL)]
    canvas = np.zeros((grid.h, grid.w, 3), np.uint8)
    good = np.zeros((grid.h // BLOCK, grid.w // BLOCK), np.uint8)
    ratio = np.zeros_like(good)
    for y0 in range(0, grid.h, TILE):
        for x0 in range(0, grid.w, TILE):
            done = render_tile(grid, views, depth, cache, order, gain, x0, y0)
            if done is None:
                continue
            img, (g, q) = done
            canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
            gy, gx = y0 // BLOCK, x0 // BLOCK
            good[gy:gy + g.shape[0], gx:gx + g.shape[1]] = g
            ratio[gy:gy + q.shape[0], gx:gx + q.shape[1]] = q
        print(f"{scale}x row {y0 // TILE + 1}/{-(-grid.h // TILE)}", flush=True)
    return canvas, good, ratio
