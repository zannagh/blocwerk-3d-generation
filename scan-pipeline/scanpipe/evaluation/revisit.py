"""Evaluation: misregistration between revisits of the same wall area.

For random pairs of keyframes more than 30 s apart that look at the same part of the main facet,
both are warped onto the facet plane at 1 mm/px around a shared centre, and phase correlation of
the high-passed images gives their residual shift in mm. Perfect poses give ~0 (holds standing
off the plane add some parallax, so pairs are also split by view-angle difference).
"""

import json
from pathlib import Path

import cv2
import numpy as np

from ..facets import Facet

G = 0.001
WIN = 384


def window_maps(f: Facet, origin_ab, K, c2w, k1=0.0, k2=0.0):
    """Image coordinates (map_x, map_y) of a WIN x WIN window on the facet at 1 mm/px."""
    xs = (np.arange(WIN) - WIN / 2 + 0.5) * G
    A, B = np.meshgrid(origin_ab[0] + xs, origin_ab[1] - xs)
    X = f.point(A, B)
    w2c = np.linalg.inv(c2w)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = -Xc[..., 2]
    x, y = Xc[..., 0] / z, -Xc[..., 1] / z
    r2 = x * x + y * y
    d = 1 + k1 * r2 + k2 * r2 * r2
    ok = (z > 0) & (r2 < 1.1 * ((K[0, 2] / K[0, 0]) ** 2 + (K[1, 2] / K[1, 1]) ** 2))  # no fold-over
    u = np.where(ok, K[0, 0] * x * d + K[0, 2], -1e4)
    v = np.where(ok, K[1, 1] * y * d + K[1, 2], -1e4)
    return u.astype(np.float32), v.astype(np.float32)


def look_at_ab(f: Facet, c2w) -> tuple[float, float, float] | None:
    C, d = c2w[:3, 3], -c2w[:3, 2]
    denom = d @ f.n
    if denom > -0.3:
        return None
    s = ((f.origin - C) @ f.n) / denom
    a, b, _ = f.to_abn(C + s * d)
    if not (f.a0 + 0.2 < a < f.a1 - 0.2 and f.b0 + 0.2 < b < f.b1 - 0.2):
        return None
    return a, b, s


def warp(img, maps):
    w = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
    v = cv2.remap(np.ones(img.shape[:2], np.float32), maps[0], maps[1], cv2.INTER_NEAREST, borderValue=0)
    return w - cv2.GaussianBlur(w, (0, 0), 6), v


def run(facet: Facet, images_dir: Path, frames, t, K, c2w, out_json: Path, pairs: int = 400, seed: int = 1,
        k1: float = 0.0, k2: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    looks = {int(f): look_at_ab(facet, c2w[f]) for f in frames}
    good = [f for f, v in looks.items() if v is not None and v[2] < 2.5]
    rows, tries = [], 0
    win = cv2.createHanningWindow((WIN, WIN), cv2.CV_32F)
    while len(rows) < pairs and tries < pairs * 40 and good:
        tries += 1
        a = good[rng.integers(len(good))]
        cands = [b for b in good if abs(t[b] - t[a]) > 30 and np.hypot(looks[a][0] - looks[b][0], looks[a][1] - looks[b][1]) < 0.15]
        if not cands:
            continue
        b = cands[rng.integers(len(cands))]
        ab = looks[a][:2]
        ga = cv2.imread(str(images_dir / f"f{a:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
        gb = cv2.imread(str(images_dir / f"f{b:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
        wa, va = warp(ga, window_maps(facet, ab, K[a], c2w[a], k1, k2))
        wb, vb = warp(gb, window_maps(facet, ab, K[b], c2w[b], k1, k2))
        if min(va.mean(), vb.mean()) < 0.95:
            continue
        (dx, dy), resp = cv2.phaseCorrelate(wa, wb, win)
        if resp > 0.08:
            angle = np.degrees(np.arccos(np.clip(c2w[a][:3, 2] @ c2w[b][:3, 2], -1, 1)))
            rows.append((a, b, np.hypot(dx, dy) * G * 1000, resp, angle))
    if not rows:
        return {"pairs": 0, "note": "no revisits of the main facet found"}
    r = np.array(rows)
    s, ang = r[:, 2], r[:, 4]
    result = {"pairs": int(len(r)), "shift_mm_p50_p90": np.percentile(s, [50, 90]).round(1).tolist(),
              "shift_mm_p50_angle_lt_20": round(float(np.median(s[ang < 20])), 1) if (ang < 20).any() else None,
              "shift_mm_p50_angle_ge_35": round(float(np.median(s[ang >= 35])), 1) if (ang >= 35).any() else None}
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump({"result": result, "pairs": r.round(3).tolist()}, handle)
    return result
