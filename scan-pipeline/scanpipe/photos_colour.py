"""Photos as the colour and exposure reference of a render.

The video's colours come from many keyframes with their own exposure, white balance and the lamp's
hot spot; a still photo shows the wall evenly in natural colour. Given a keyframe render and the
photos sampled onto the same pixels:
1. one luma tone curve (quantile matching on the shared pixels, clipped highlights left out) gives the
   render the photos' brightness and contrast without shifting hues; per-channel gains from the mid-tones
   give it their colour balance,
2. a smooth exposure field (luminance ratio, blurred over about SIGMA_M on the wall) takes out the
   remaining large-scale brightness differences where a photo sees the surface and fades to 1 away from it,
3. pixels no keyframe saw (black) or saw blown out (clipped near the lamp) take the photo's colour where a
   photo sees them.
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


LUMA = np.array([0.0722, 0.7152, 0.2126], np.float32)  # BGR weights


def luma_curve(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """256-entry LUT that gives src's luma the distribution of dst's (quantile matching, monotone)."""
    q = np.linspace(0.5, 99.5, 100)
    xs = np.maximum.accumulate(np.percentile(src, q) + np.arange(len(q)) * 1e-6)
    return np.clip(np.interp(np.arange(256), np.r_[0, xs, 255], np.r_[0, np.percentile(dst, q), 255]), 0, 255)


def balance_gains(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per-channel gains (BGR) that move src's mid-tone colour balance to dst's, luma kept."""
    g = np.median(dst, axis=0) / np.maximum(np.median(src, axis=0), 1e-3)
    return g / float(g @ LUMA)


def apply_tone(bgr: np.ndarray, curve: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Luma through `curve` (chroma kept: all channels scale together), then the colour balance."""
    x = bgr.astype(np.float32)
    y = x @ LUMA
    scale = np.interp(y, np.arange(256), curve) / np.maximum(y, 1.0)
    return np.clip(x * scale[..., None] * gains, 0, 255).astype(np.uint8)


def _small(img: np.ndarray, width: int) -> np.ndarray:
    s = width / img.shape[1]
    return cv2.resize(img, (width, max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)


def exposure_field(render_lin, photo_lin, valid, out_shape) -> np.ndarray:
    """Per-pixel luminance gain photo / render, smooth, 1 where no photo sees the surface."""
    lum = LUMA
    ratio = np.log(np.clip((photo_lin @ lum + 1e-3) / (render_lin @ lum + 1e-3), 1 / MAX_GAIN, MAX_GAIN))
    m = valid.astype(np.float32)
    sigma = SIGMA_FRAC * valid.shape[1]
    num = cv2.GaussianBlur(ratio * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    field = np.exp(num / np.maximum(den, 1e-3) * np.clip(den / 0.2, 0, 1))
    return cv2.resize(field, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_LINEAR)


def photo_where_video_failed(out, render, photo, weight, seen, clip=250, feather_frac=0.002):
    """Photo pixels where a photo sees the surface but the keyframes do not (unseen, black) or are blown
    out (clipped near the lamp); the clipped areas blend in over a soft edge."""
    sees = weight > 0
    ph = np.clip(photo, 0, 255).astype(np.uint8)
    hole = ~seen & sees
    out = out.copy()
    out[hole] = ph[hole]
    blown = (seen & (render.max(-1) >= clip)).astype(np.float32)
    sigma = max(feather_frac * render.shape[1], 1.0)
    m = np.clip(cv2.GaussianBlur(blown, (0, 0), sigma) * 2, 0, 1) * sees
    out = (out * (1 - m[..., None]) + ph * m[..., None]).astype(np.uint8)
    return out, int(hole.sum()), int((blown > 0).sum())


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
    sel = calm & (r8.max(-1) < 245) & (p8.max(-1) < 245)  # clipped highlights carry no colour
    rs, ps = r8[sel].astype(np.float32), p8[sel].astype(np.float32)
    curve = luma_curve(rs @ LUMA, ps @ LUMA)
    toned_small = apply_tone(r8, curve, np.ones(3, np.float32))
    mid = sel & (toned_small @ LUMA > 40) & (toned_small @ LUMA < 220)
    gains = balance_gains(toned_small[mid].astype(np.float32), p8[mid].astype(np.float32))
    toned = apply_tone(render, curve, gains)
    field = exposure_field(to_linear(apply_tone(r8, curve, gains)), to_linear(p8), v_small, render.shape[:2])
    out = to_srgb(to_linear(toned) * field[..., None])
    out[~seen] = 0
    filled, clipped = 0, 0
    if fill:
        out, filled, clipped = photo_where_video_failed(out, render, photo, weight, seen)
    stats = {"matched_px": int(both.sum()),
             "luma_curve_at_64_128_192": curve[[64, 128, 192]].round(1).tolist(),
             "gains_bgr": gains.round(3).tolist(), "filled_px": filled, "clipped_px_from_photo": clipped,
             "exposure_gain_p10_p90": np.percentile(field[both], [10, 90]).round(3).tolist()}
    return out, stats


def harmonise(reference, layer, grid, reference_view: np.ndarray, sample) -> tuple[np.ndarray, np.ndarray]:
    """(luma curve, gains) that bring `layer`'s photo to `reference`'s exposure and colour balance, fitted
    on the surface both photos see from the reference camera (`grid`, `reference_view` = reference photo
    resampled to it, `sample` = sample_layers)."""
    other, w_other = sample([layer], grid)
    _, w_ref = sample([reference], grid)
    both = (w_other > 0) & (w_ref > 0)
    if both.mean() < 0.01:
        return np.arange(256, dtype=np.float64), np.ones(3, np.float32)
    o8, r8 = np.clip(other, 0, 255).astype(np.uint8), reference_view
    sel = both & (o8.max(-1) < 245) & (r8.max(-1) < 245)
    curve = luma_curve(o8[sel].astype(np.float32) @ LUMA, r8[sel].astype(np.float32) @ LUMA)
    toned = apply_tone(o8, curve, np.ones(3, np.float32))
    mid = sel & (toned @ LUMA > 40) & (toned @ LUMA < 220)
    return curve, balance_gains(toned[mid].astype(np.float32), r8[mid].astype(np.float32))
