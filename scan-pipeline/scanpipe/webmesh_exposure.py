"""Brings the side facets' wall images to the main facet's brightness and white balance.

Each facet's image has its own views and exposure. All facets are the same plywood, so where two facets of the web
mesh meet, the plywood's colour in a strip on either side of the seam gives the difference. Holds are left out by
their colour. (The same points in both images are no use: facets often meet at a step, where one image sees a
shadowed side.) One gain per facet and channel (the main facet fixed at 1, others solved over the graph of facets that
touch), then what is left along each seam is blended out over REACH.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TOUCH = 0.03  # m: vertices of two facets this close lie on their seam
STRIP = 0.3  # m: the plywood colour at a point is averaged over a window this wide
GRID = 0.01  # m per pixel of the plywood colour map
PLY_HUE, PLY_SATURATION, PLY_VALUE = (5, 28), (25, 200), (40, 245)  # OpenCV HSV of lit, unclipped plywood
PLY_SHARE = 0.05  # of a window: less plywood than this says nothing
REACH = 0.5  # m: the seam correction fades out over this distance
CELL = 0.02  # m: grid of the seam correction
MIN_SAMPLES = 30
LIMIT = np.log(2.5)


def to_linear(bgr):
    x = np.asarray(bgr, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(lin):
    x = np.clip(lin, 0, 1)
    return np.clip(np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)


def plywood_map(image, facet) -> np.ndarray:
    """Per GRID pixel of the facet the linear BGR of the plywood within STRIP around it; NaN where there is too little."""
    size = (max(int((facet.a1 - facet.a0) / GRID), 1), max(int((facet.b1 - facet.b0) / GRID), 1))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    ply = np.ones(h.shape, bool)
    for channel, (lo, hi) in ((h, PLY_HUE), (s, PLY_SATURATION), (v, PLY_VALUE)):
        ply &= (channel >= lo) & (channel <= hi)
    window = (int(STRIP / GRID) | 1,) * 2
    total = cv2.boxFilter(to_linear(small) * ply[..., None], -1, window, borderType=cv2.BORDER_CONSTANT)
    share = cv2.boxFilter(ply.astype(np.float32), -1, window, borderType=cv2.BORDER_CONSTANT)
    out = total / np.maximum(share, 1e-6)[..., None]
    out[share < PLY_SHARE] = np.nan
    return out


def sample(ply, facet, points) -> np.ndarray:
    """The plywood colour at world points, projected along the facet's normal; points beside it read its edge."""
    a, b, _ = facet.to_abn(points)
    x = np.clip(((a - facet.a0) / GRID).astype(int), 0, ply.shape[1] - 1)
    y = np.clip(((facet.b1 - b) / GRID).astype(int), 0, ply.shape[0] - 1)
    return ply[y, x]


def seams(vertices, triangles, owner, count: int) -> dict:
    """(i, j) -> points where facets i and j of the mesh touch."""
    used = [np.unique(triangles[owner == i]) for i in range(count)]
    trees = [cKDTree(vertices[u]) if len(u) else None for u in used]
    out = {}
    for i in range(count):
        for j in range(i + 1, count):
            if trees[i] is None or trees[j] is None:
                continue
            d, _ = trees[j].query(vertices[used[i]], distance_upper_bound=TOUCH)
            if np.isfinite(d).sum() >= MIN_SAMPLES:
                out[i, j] = vertices[used[i]][np.isfinite(d)]
    return out


def pairs(maps, facets, found) -> dict:
    """(i, j) -> (points, log plywood colour of i, of j) where both sides of the seam have plywood."""
    out = {}
    for (i, j), points in found.items():
        ci, cj = sample(maps[i], facets[i], points), sample(maps[j], facets[j], points)
        ok = np.isfinite(ci).all(1) & np.isfinite(cj).all(1)
        if ok.sum() >= MIN_SAMPLES:
            out[i, j] = points[ok], np.log(ci[ok] + 1e-3), np.log(cj[ok] + 1e-3)
    return out


def solve_gains(samples: dict, count: int) -> np.ndarray:
    """Log gain per facet and channel: facet 0 stays 0, touching facets agree in the median."""
    rows, rhs = [], []
    for (i, j), (points, li, lj) in samples.items():
        w = np.sqrt(len(points))
        row = np.zeros(count)
        row[i], row[j] = w, -w
        rows.append(row)
        rhs.append(w * np.median(lj - li, axis=0))
    anchor = np.eye(count) * 1e-3  # facets nothing touches keep their exposure
    anchor[0, 0] = 1e4
    A = np.concatenate([np.array(rows).reshape(-1, count), anchor])
    b = np.concatenate([np.array(rhs).reshape(-1, 3), np.zeros((count, 3))])
    return np.clip(np.linalg.lstsq(A, b, rcond=None)[0], -LIMIT, LIMIT)


def residuals(samples: dict, gains: np.ndarray, i: int):
    """(points, log correction) facet i still needs on its seams: to the main facet fully, to another half way."""
    points, rest = [], []
    for (a, b), (p, la, lb) in samples.items():
        if i not in (a, b):
            continue
        other = b if i == a else a
        mine, theirs = (la, lb) if i == a else (lb, la)
        diff = (theirs + gains[other]) - (mine + gains[i])
        points.append(p)
        rest.append(np.clip(diff if other == 0 else diff / 2, -LIMIT, LIMIT))
    return (np.concatenate(points), np.concatenate(rest)) if points else (np.zeros((0, 3)), np.zeros((0, 3)))


def seam_field(facet, points, rest, reach: float = REACH) -> np.ndarray:
    """The correction over the facet's image (coarse grid, rows from b1 down): the seam's, fading with distance."""
    w = int(np.ceil((facet.a1 - facet.a0) / CELL))
    h = int(np.ceil((facet.b1 - facet.b0) / CELL))
    total, count = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    if not len(points):
        return total
    a, b, _ = facet.to_abn(points)
    x = np.clip(((a - facet.a0) / CELL).astype(int), 0, w - 1)
    y = np.clip(((facet.b1 - b) / CELL).astype(int), 0, h - 1)
    np.add.at(total, (y, x), rest)
    np.add.at(count, (y, x), 1)
    on = count > 0
    smooth = np.dstack([ndimage.gaussian_filter(total[..., k], 4) for k in range(3)])
    smooth /= np.maximum(ndimage.gaussian_filter(count, 4), 1e-9)[..., None]
    dist, (iy, ix) = ndimage.distance_transform_edt(~on, return_indices=True)
    t = np.clip(1 - dist * CELL / reach, 0, 1)
    return (smooth[iy, ix] * (t * t * (3 - 2 * t))[..., None]).astype(np.float32)


def corrected(image, gain, field):
    full = cv2.resize(field, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = to_srgb(to_linear(image) * np.exp(gain + full).astype(np.float32))
    out[image.max(-1) < 6] = 0  # unseen stays unseen
    return out


def match(images, facets, vertices, triangles, owner):
    """(images with the side facets matched to the first, gains per facet as linear BGR factors)."""
    samples = pairs([plywood_map(im, f) for im, f in zip(images, facets)], facets,
                    seams(vertices, triangles, owner, len(facets)))
    gains = solve_gains(samples, len(facets))
    out = [images[0]]
    for i in range(1, len(images)):
        out.append(corrected(images[i], gains[i], seam_field(facets[i], *residuals(samples, gains, i))))
    return out, np.exp(gains).round(3)
