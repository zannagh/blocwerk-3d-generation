"""Orthophoto pass 2: render a facet tile by tile at full resolution.

Per output pixel: the surface point (height from the dense mesh), the cell's ordered views (pass 1),
and the first of them that sees the point unoccluded. Each view's image is sampled at the
projected points (gain applied); the views are blended with a multi-band blender so seams carry no
exposure step and no hard edge. Seams are scored on the fly: at sampled seam points both views'
patches are phase-correlated; the shift in mm, split into hold (relief > 1 cm) and plywood.
"""

from dataclasses import replace

import cv2
import numpy as np

from .ortho_labels import CELL

TILE = 1024
PAD = 64
SEAM_WIN = 64


def tile_views(views, depth, cache, X, nrm, order, gains):
    """Per pixel label (view index) and the warped images of the used views. Pixels that no view sees
    unoccluded fall back to the first ordered view that has them in frame (the flat-plane behaviour);
    `fallback` marks them."""
    h, w = X.shape[:2]
    label = np.full((h, w), -1, np.int32)
    warped = {}
    for k in range(order.shape[-1]):
        need = label < 0
        cand = np.unique(order[..., k][need])
        for j in cand[cand >= 0]:
            sel = need & (order[..., k] == j)
            if sel.any():
                ok, _, _ = sample_view(views, depth, cache, j, X, nrm, gains.get(int(j), 1.0), warped)
                label[sel & ok] = j
    fallback = np.zeros((h, w), bool)
    for k in range(order.shape[-1]):
        need = (label < 0) & (order[..., k] >= 0)
        for j in np.unique(order[..., k][need]):
            sel = need & (order[..., k] == j)
            _, _, inside = sample_view(views, depth, cache, j, X, nrm, gains.get(int(j), 1.0), warped)
            label[sel & inside] = j
            fallback |= sel & inside
    return label, warped, fallback


def sample_view(views, depth, cache, j, X, nrm, gain, warped):
    """(unoccluded mask, image, in-frame mask) of view j sampled at the points X; cached per tile."""
    if j in warped:
        img, ok, inside = warped[j]
        return ok, img, inside
    u, v, z, dist = views.project(j, X)
    W, H = views.size
    to_cam = views.c2w[j, :3, 3] - X
    cos = np.einsum("...i,...i->...", to_cam, nrm) / np.maximum(dist, 1e-6)
    inside = (z > 0.15) & (u > 2) & (u < W - 3) & (v > 2) & (v < H - 3)
    ok = inside & (cos > np.cos(np.radians(80)))
    ok[ok] = depth.visible(j, u[ok], v[ok], dist[ok], z[ok])
    img = cv2.remap(cache.get(j), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    if gain != 1.0:
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    warped[j] = (img, ok, inside)
    return ok, img, inside


def blend(label, warped) -> np.ndarray:
    h, w = label.shape
    used = [j for j in np.unique(label) if j >= 0]
    if len(used) == 1:
        return np.where((label >= 0)[..., None], warped[used[0]][0], 0).astype(np.uint8)
    blender = cv2.detail_MultiBandBlender(0, 5)
    blender.prepare((0, 0, w, h))
    for j in used:
        mask = (label == j).astype(np.uint8) * 255
        blender.feed(warped[j][0].astype(np.int16), mask, (0, 0))
    out, _ = blender.blend(None, None)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[label < 0] = 0
    return out


def fill_small_holes(img, label, g, max_area_m2=25e-4, max_width_m=0.015):
    """Inpaints unlabelled gaps that no view saw (occlusion shadows under holds, cracks, thin strips):
    components up to `max_area_m2`, and any part thinner than `max_width_m`. Large gaps stay black.
    Returns the image and the inpainted mask."""
    holes = (label < 0).astype(np.uint8)
    if not holes.any():
        return img, holes.astype(bool)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    max_px = max_area_m2 / g ** 2
    h, w = holes.shape
    # a component touching the tile border may continue in the next tile: never "small"
    inner = [i for i in range(1, n) if stats[i, cv2.CC_STAT_LEFT] > 0 and stats[i, cv2.CC_STAT_TOP] > 0
             and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < w
             and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < h]
    small = np.isin(comp, [i for i in inner if stats[i, cv2.CC_STAT_AREA] <= max_px])
    k = max(int(max_width_m / g), 3)
    thick = cv2.morphologyEx(holes, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = (small | (holes.astype(bool) & ~thick.astype(bool))).astype(np.uint8)
    if not mask.any():
        return img, mask.astype(bool)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA), mask.astype(bool)


def seam_shifts(label, warped, height, g, step=48):
    """(shift_mm, is_hold) at sampled seam points between two views valid on both sides."""
    rows = []
    edges = (label[:, 1:] != label[:, :-1]) & (label[:, 1:] >= 0) & (label[:, :-1] >= 0)
    ys, xs = np.nonzero(edges)
    if not len(ys):
        return rows
    pick = np.unique((ys // step) * 100000 + xs // step, return_index=True)[1]
    win = cv2.createHanningWindow((SEAM_WIN, SEAM_WIN), cv2.CV_32F)
    r = SEAM_WIN // 2
    for i in pick:
        y, x = ys[i], xs[i]
        a, b = label[y, x], label[y, x + 1]
        if y < r or x < r or y + r > label.shape[0] or x + r > label.shape[1]:
            continue
        sl = (slice(y - r, y + r), slice(x - r, x + r))
        if warped[a][1][sl].mean() < 0.95 or warped[b][1][sl].mean() < 0.95:
            continue
        pa = _highpass(warped[a][0][sl])
        pb = _highpass(warped[b][0][sl])
        (dx, dy), resp = cv2.phaseCorrelate(pa, pb, win)
        if resp > 0.05:
            rows.append((float(np.hypot(dx, dy) * g * 1000), bool(np.ptp(height[sl]) > 0.01)))
    return rows


def _highpass(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 3)


def height_code(height, hit):
    """u16 = round((h_mm + 50) * 10), 0 = no surface (the app's height-map encoding)."""
    code = np.clip(np.round((height * 1000 + 50) * 10), 1, 65535).astype(np.uint16)
    return np.where(hit, code, 0).astype(np.uint16)


def render(grid, views, depth, cache, topv, gains, canvas, heights=None):
    """Fills `canvas` (h, w, 3 uint8) tile by tile; returns seam rows and the label usage."""
    seams, used = [], set()
    counts = {"inpainted_px": 0, "rendered_px": 0, "fallback_px": 0}
    for y0 in range(0, grid.h, TILE):
        for x0 in range(0, grid.w, TILE):
            ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
            yb, xb = min(y0 + TILE + PAD, grid.h), min(x0 + TILE + PAD, grid.w)
            ys, xs = np.mgrid[ya:yb, xa:xb]
            order = topv[ys // CELL, xs // CELL]
            if (order[..., 0] < 0).all():
                continue
            X, nrm, height = grid.surface(xs.astype(float), ys.astype(float))
            if heights is not None and grid.last_hit is not None:
                hc = height_code(height, grid.last_hit)
                heights[y0:min(y0 + TILE, grid.h), x0:min(x0 + TILE, grid.w)] = \
                    hc[y0 - ya:y0 - ya + min(TILE, grid.h - y0), x0 - xa:x0 - xa + min(TILE, grid.w - x0)]
            label, warped, fallback = tile_views(views, depth, cache, X, nrm, order, gains)
            img, filled = fill_small_holes(blend(label, warped), label, grid.g)
            canvas[y0:min(y0 + TILE, grid.h), x0:min(x0 + TILE, grid.w)] = \
                img[y0 - ya:y0 - ya + min(TILE, grid.h - y0), x0 - xa:x0 - xa + min(TILE, grid.w - x0)]
            core = np.zeros(label.shape, bool)
            core[y0 - ya:y0 - ya + TILE, x0 - xa:x0 - xa + TILE] = True
            if grid.flat:  # classify seams by the real relief, not the flat plane's zero height
                height = replace(grid, flat=False).surface(xs.astype(float), ys.astype(float))[2]
            seams += seam_shifts(np.where(core, label, -1), warped, height, grid.g)
            used.update(int(j) for j in np.unique(label) if j >= 0)
            counts["inpainted_px"] += int(filled[core].sum())
            counts["rendered_px"] += int((label[core] >= 0).sum())
            counts["fallback_px"] += int(fallback[core].sum())
    return seams, used, counts
