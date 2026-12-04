"""The wall as a picture of heights over a plane: used to find and to check the position along the wall."""

import cv2
import numpy as np

CELL = 0.02  # the reference cloud is thinned to 12 mm
TOP = 0.15  # m, higher things count as this high
TILE = STEP = 20  # cells (40 cm)
MIN_VALID = 0.7
MIN_RELIEF = 0.006  # m, standard deviation a tile needs to say anything


def height_map(points, facet, box) -> np.ndarray:
    """Highest point per cell over the facet plane (nan = none); rows along b, columns along a. box in metres."""
    a, b, h = facet.to_abn(points)
    w, rows = int(np.ceil((box[1] - box[0]) / CELL)), int(np.ceil((box[3] - box[2]) / CELL))
    ok = (a >= box[0]) & (a < box[1]) & (b >= box[2]) & (b < box[3]) & (h > -0.03) & (h < 0.4)
    col = np.minimum(((a[ok] - box[0]) / CELL).astype(int), w - 1)
    row = np.minimum(((b[ok] - box[2]) / CELL).astype(int), rows - 1)
    out = np.full(rows * w, -np.inf)
    np.maximum.at(out, row * w + col, np.clip(h[ok], -0.03, TOP))
    out[~np.isfinite(out)] = np.nan
    return out.reshape(rows, w)


def filled(m: np.ndarray) -> np.ndarray:
    """Small gaps closed with the neighbours' mean, the rest at the median; zero mean."""
    ok = np.isfinite(m).astype(np.float32)
    total = cv2.blur(np.nan_to_num(m).astype(np.float32), (5, 5))
    share = cv2.blur(ok, (5, 5))
    near = np.where(share > 0.05, total / np.maximum(share, 1e-6), 0)
    out = np.where(ok > 0, np.nan_to_num(m), near).astype(np.float32)
    known = (ok > 0) | (share > 0.05)
    out[~known] = np.median(out[known])
    return out - out[known].mean()


def shift_search(ref: np.ndarray, new: np.ndarray, reach: float = 2.5):
    """(dx, dy in m to add to a reference position to reach the new one, correlation, best rival's correlation)."""
    r, n = (cv2.GaussianBlur(filled(m), (0, 0), 2) for m in (ref, new))
    shape = [a + b for a, b in zip(r.shape, n.shape)]

    def cross(x, y):
        return np.fft.irfft2(np.conj(np.fft.rfft2(x, shape)) * np.fft.rfft2(y, shape), shape)
    one_r, one_n = np.ones_like(r), np.ones_like(n)
    overlap = cross(one_r, one_n)
    energy = np.sqrt(np.maximum(cross(r ** 2, one_n) * cross(one_r, n ** 2), 1e-12))
    score = np.where(overlap > 0.4 * r.size, cross(r, n) / energy, -1)
    ys, xs = (np.fft.fftfreq(k, 1 / k).astype(int) for k in shape)
    score[(np.abs(ys) * CELL > reach), :] = -1
    score[:, (np.abs(xs) * CELL > reach)] = -1
    y, x = np.unravel_index(score.argmax(), score.shape)
    best = float(score[y, x])
    far = (np.abs(ys - ys[y])[:, None] * CELL > 0.15) | (np.abs(xs - xs[x])[None] * CELL > 0.15)
    return xs[x] * CELL, ys[y] * CELL, best, float(score[far].max())


def tiles(ref: np.ndarray, new: np.ndarray):
    """Per 40 cm tile with relief: (row, column, shift in mm, correlation of the two height pictures)."""
    out = []
    window = cv2.createHanningWindow((TILE, TILE), cv2.CV_32F)
    valid = np.isfinite(ref) & np.isfinite(new)
    for y in range(0, ref.shape[0] - TILE + 1, STEP):
        for x in range(0, ref.shape[1] - TILE + 1, STEP):
            cut = np.s_[y:y + TILE, x:x + TILE]
            if valid[cut].mean() < MIN_VALID or np.nanstd(ref[cut]) < MIN_RELIEF:
                continue
            p, q = filled(ref[cut]), filled(new[cut])
            (dx, dy), _ = cv2.phaseCorrelate(p, q, window)
            both = valid[cut]
            ncc = np.corrcoef(ref[cut][both], new[cut][both])[0, 1]
            out.append((y, x, float(np.hypot(dx, dy)) * CELL * 1000, float(ncc)))
    return np.array(out).reshape(-1, 4)
