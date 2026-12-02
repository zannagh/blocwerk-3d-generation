"""Photos as the colour and exposure reference of a render.

The video's colours come from many keyframes with their own exposure, white balance and the lamp's
hot spot; a still photo shows the wall evenly in natural colour. Given a keyframe render and the
photos sampled onto the same pixels:
1. per-channel tone curves (quantile matching on the shared pixels) give the render the photos' colour
   balance and contrast,
2. a smooth exposure field (luminance ratio, blurred over about SIGMA_M on the wall) takes out the
   remaining large-scale brightness differences where a photo sees the surface and fades to 1 away from it,
3. pixels no keyframe saw (black) take the photo's colour where a photo sees them.
Detail stays the keyframes'; only low frequencies follow the photos.
"""

import cv2
import numpy as np

WORK = 512  # the fits run on a copy about this wide
SIGMA_FRAC = 0.04  # exposure field blur, as a fraction of the image width
MAX_GAIN = 2.0


def to_linear(bgr: np.ndarray) -> np.ndarray:
    x = bgr.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0, 1)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.clip(s * 255 + 0.5, 0, 255).astype(np.uint8)


def tone_curves(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per-channel 256-entry LUTs (uint8 -> uint8) that give src the value distribution of dst
    (quantile matching on the same pixels; monotone by construction)."""
    q = np.linspace(0.5, 99.5, 100)
    luts = []
    for c in range(3):
        xs, ys = np.percentile(src[:, c], q), np.percentile(dst[:, c], q)
        xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-6)
        lut = np.interp(np.arange(256), np.r_[0, xs, 255], np.r_[0, ys, 255])
        luts.append(np.clip(lut, 0, 255))
    return np.stack(luts, 1)


def apply_curves(bgr: np.ndarray, luts: np.ndarray) -> np.ndarray:
    out = np.empty_like(bgr)
    for c in range(3):
        out[..., c] = cv2.LUT(bgr[..., c], luts[:, c].round().astype(np.uint8))
    return out


def _small(img: np.ndarray, width: int) -> np.ndarray:
    s = width / img.shape[1]
    return cv2.resize(img, (width, max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)


def exposure_field(render_lin, photo_lin, valid, out_shape) -> np.ndarray:
    """Per-pixel luminance gain photo / render, smooth, 1 where no photo sees the surface."""
    lum = np.array([0.0722, 0.7152, 0.2126], np.float32)  # BGR weights
    ratio = np.log(np.clip((photo_lin @ lum + 1e-3) / (render_lin @ lum + 1e-3), 1 / MAX_GAIN, MAX_GAIN))
    m = valid.astype(np.float32)
    sigma = SIGMA_FRAC * valid.shape[1]
    num = cv2.GaussianBlur(ratio * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    field = np.exp(num / np.maximum(den, 1e-3) * np.clip(den / 0.2, 0, 1))
    return cv2.resize(field, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_LINEAR)


def match_to_photos(render: np.ndarray, photo: np.ndarray, weight: np.ndarray, fill: bool = True):
    """The render recoloured by the photos sampled on the same pixels (photo, weight from sample_layers)."""
    seen = render.sum(-1) > 0
    both = seen & (weight > 0)
    if both.mean() < 0.01:
        return render, {"matched_px": 0}
    r8, p8 = _small(render, WORK), _small(np.clip(photo, 0, 255).astype(np.uint8), WORK)
    v_small = _small(both.astype(np.uint8), WORK) > 0
    # edges of holds and occluders disagree most: fit on pixels away from strong gradients
    grad = cv2.Laplacian(cv2.cvtColor(r8, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    calm = v_small & (np.abs(grad) < np.percentile(np.abs(grad[v_small]), 70))
    luts = tone_curves(r8[calm].astype(np.float32), p8[calm].astype(np.float32))
    toned = apply_curves(render, luts)
    field = exposure_field(to_linear(apply_curves(r8, luts)), to_linear(p8), v_small, render.shape[:2])
    out = to_srgb(to_linear(toned) * field[..., None])
    out[~seen] = 0
    filled = 0
    if fill:
        hole = ~seen & (weight > 0)
        out[hole] = np.clip(photo[hole], 0, 255).astype(np.uint8)
        filled = int(hole.sum())
    stats = {"matched_px": int(both.sum()), "curve_at_64_128_192": luts[[64, 128, 192]].round(1).tolist(), "filled_px": filled,
             "exposure_gain_p10_p90": np.percentile(field[both], [10, 90]).round(3).tolist()}
    return out, stats
