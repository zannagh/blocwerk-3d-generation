"""Hold outlines from the 3D relief, optionally sharpened with the wall image's colour (OpenCV)."""

import cv2
import numpy as np
from scipy import ndimage

from .evidence import distance, window
from .heightmap import smooth_relief

SEED, REACH = 0.35, 1.35  # shares of the detection's half-size: start area, furthest growth
FLOOR_MM, FLOOR_SHARE = 4.0, 0.2  # wall ends and hold starts at this relief, or this share of the hold's own


def seeds(hm, relief, dets, floor_mm=FLOOR_MM, floor_share=FLOOR_SHARE, reach=REACH):
    """Watershed markers (1 = wall, i + 2 = detection i; small holds over big ones) and the area holds may take."""
    markers = np.zeros(relief.shape, np.int32)
    allowed = np.zeros(relief.shape, bool)
    for i in sorted(range(len(dets)), key=lambda i: -dets[i].half):
        x, y = hm.xy(dets[i].a, dets[i].b)
        r = max(dets[i].half / hm.cell, 3.0)
        win = window(relief.shape, x, y, int(r * 2) + 1)
        if win is None:
            continue
        d, z = distance(win, x, y), relief[win]
        top = np.percentile(z[d < r], 85) if (d < r).any() else 0.0
        hold = z > max(floor_mm, floor_share * top)
        allowed[win] |= hold & (d < reach * r)
        markers[win][(d < max(SEED * r, 2)) & hold] = i + 2
    markers[~allowed] = 1
    return markers, allowed


def label_holds(hm, dets, floor_mm=FLOOR_MM, floor_share=FLOOR_SHARE, reach=REACH) -> np.ndarray:
    relief = smooth_relief(hm)
    markers, allowed = seeds(hm, relief, dets, floor_mm, floor_share, reach)
    smooth = cv2.GaussianBlur(relief, (0, 0), 1)
    slope = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    image = cv2.cvtColor(np.clip(slope * 6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    labels = cv2.watershed(image, markers)
    labels[~allowed] = 1
    return close_borders(labels, allowed)


def close_borders(labels: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Gives watershed's one-pixel border lines (-1) to the hold next to them; touching holds both lose nothing else."""
    out = labels.copy()
    for _ in range(2):
        grown = cv2.dilate(np.where(out > 1, out, 0).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        fill = (out <= 1) & allowed & (labels == -1) & (grown > 1)
        out[fill] = grown[fill]
    return out


def largest_piece(mask: np.ndarray) -> np.ndarray:
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 1:
        return mask
    return ndimage.binary_fill_holes(lab == 1 + int(np.bincount(lab.ravel())[1:].argmax()))


def sharpen(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """GrabCut limited to a band around the 3D mask; the mask itself when it is too small or colour fails."""
    kernel, m = np.ones((3, 3), np.uint8), mask.astype(np.uint8)
    core, wide = cv2.erode(m, kernel, iterations=2), cv2.dilate(m, kernel, iterations=3)
    if core.sum() < 20:
        return mask
    trimap = np.full(mask.shape, cv2.GC_BGD, np.uint8)
    trimap[wide > 0], trimap[m > 0], trimap[core > 0] = cv2.GC_PR_BGD, cv2.GC_PR_FGD, cv2.GC_FGD
    try:
        cv2.grabCut(image, trimap, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    return (trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)


def polygon(hm, mask, x0, y0):
    """The largest contour as facet coordinates (mm), along pixel edges (traced at 4x, so half a fine pixel is lost)."""
    fine = cv2.resize(np.pad(mask.astype(np.uint8), 1), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(fine, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 3.0, True)[:, 0, :]
    a, b = hm.ab((c[:, 0] + 0.5) / 4 - 1 + x0, (c[:, 1] + 0.5) / 4 - 1 + y0)
    return np.stack([a, b], 1).round(1).tolist() if len(c) >= 3 else None


def add_outlines(hm, dets, min_mm2: float, image=None):
    """Sets `outline` (facet mm) on every detection whose mask is at least min_mm2; the others are dropped.

    image: the facet orthophoto at the height map's grid, to sharpen the masks with colour."""
    labels = label_holds(hm, dets)
    out = []
    for i, d in enumerate(dets):
        x, y = hm.xy(d.a, d.b)
        win = window(labels.shape, x, y, int(max(d.half / hm.cell, 3.0) * 2 + 12))
        if win is None:
            continue
        mask = labels[win] == i + 2
        if mask.sum() * hm.cell ** 2 < min_mm2:
            continue
        mask = largest_piece(mask)
        if image is not None:
            mask = largest_piece(sharpen(image[win].copy(), mask))
        d.outline = polygon(hm, mask, win[1].start, win[0].start)
        out.append(d)
    return out
