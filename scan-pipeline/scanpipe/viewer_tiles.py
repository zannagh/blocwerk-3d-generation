"""Applies a photo's fit to its renders and writes the tile pyramid (WebP with alpha, at most LIMIT bytes)."""

import io

import cv2
import numpy as np
from PIL import Image

from .photos_colour import to_linear, to_srgb

TILE, STRIP, LIMIT = 1536, 1024, 400_000


def sample_1x(field, scale, y0, h, w):
    """A photo-sized field read at the pixels of a strip of the `scale` image."""
    xs, ys = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / scale - 0.5,
                         (np.arange(y0, y0 + h, dtype=np.float32) + 0.5) / scale - 0.5)
    return cv2.remap(field, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def strip(render, fit, scale, y0):
    """(BGR, alpha) of rows y0.. of the fitted `scale` render."""
    h, w = min(STRIP, render.shape[0] - y0), render.shape[1]
    alpha = sample_1x(fit["alpha"], scale, y0, h, w)
    if not alpha.any():
        return np.zeros((h, w, 3), np.uint8), alpha
    flow = sample_1x(fit["flow"], scale, y0, h, w) * scale
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(y0, y0 + h, dtype=np.float32))
    mx, my = xs + flow[..., 0], ys + flow[..., 1]
    top = max(int(my.min()) - 4, 0)
    moved = cv2.remap(render[top:min(int(my.max()) + 5, render.shape[0])], mx, my - top, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT)
    return to_srgb(to_linear(moved) * sample_1x(fit["gain"], scale, y0, h, w)), alpha


def fitted(render, fit, scale) -> np.ndarray:
    """The whole fitted level as BGRA."""
    out = np.zeros((*render.shape[:2], 4), np.uint8)
    for y0 in range(0, render.shape[0], STRIP):
        bgr, alpha = strip(render, fit, scale, y0)
        a = (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)
        out[y0:y0 + len(a), :, :3] = bgr * (a[..., None] > 0)
        out[y0:y0 + len(a), :, 3] = a
    return out


def halved(bgra):
    """Half size with colour weighted by alpha, so transparent black does not darken the edges."""
    f = bgra.astype(np.float32)
    f[..., :3] *= f[..., 3:] / 255
    small = cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)
    small[..., :3] /= np.maximum(small[..., 3:] / 255, 1e-3)
    return np.clip(small + 0.5, 0, 255).astype(np.uint8)


def encode(bgra) -> bytes:
    """WebP of at most LIMIT bytes: lower quality first; grain no quality can pay for is smoothed away."""
    for blur, quality in [(0, q) for q in range(80, 23, -7)] + [(0.7, 60), (1.2, 50), (2.0, 40), (4.0, 30)]:
        image = bgra if not blur else np.dstack([cv2.GaussianBlur(bgra[..., :3], (0, 0), blur), bgra[..., 3]])
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)).save(buf, "WEBP", quality=quality)
        if buf.tell() <= LIMIT:
            return buf.getvalue()
    raise RuntimeError(f"a tile stays over {LIMIT} bytes even smoothed")


def write_tiles(bgra, folder) -> list[str]:
    """Tiles `col_row.webp`; fully transparent ones are left out. Returns their names."""
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("*.webp"):
        stale.unlink()
    names = []
    for row in range(-(-bgra.shape[0] // TILE)):
        for col in range(-(-bgra.shape[1] // TILE)):
            t = bgra[row * TILE:(row + 1) * TILE, col * TILE:(col + 1) * TILE]
            if t[..., 3].any():
                (folder / f"{col}_{row}.webp").write_bytes(encode(t))
                names.append(f"{col}_{row}")
    return names
