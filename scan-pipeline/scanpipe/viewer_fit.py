"""Fits the render to the photo at the photo's resolution (a smooth displacement, a local colour gain) and decides
where it may cover the photo: good keyframe data, sharper than the photo, and agreeing with it."""

import cv2
import numpy as np

from . import viewer_coverage
from .photos_colour import to_linear, to_srgb

FLOW_SIGMA, WIDE_SIGMA, GAIN_SIGMA = 10.0, 60.0, 12.0  # photo px
MAX_SHIFT = 30.0
MIN_RATIO = 1.3  # keyframe px per mm over the photo's
NCC_MIN, COLOUR_MAX, MIN_PIECE = 0.35, 28, 900


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def normalised(bgr, valid):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = g - blur(g, 8)
    d /= np.sqrt(blur(d * d, 8)) + 6
    return np.where(valid, np.clip(128 + 55 * d, 0, 255), 128).astype(np.uint8)


def warp(img, flow, inter=cv2.INTER_CUBIC):
    h, w = flow.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xs + flow[..., 0], ys + flow[..., 1], inter, borderMode=cv2.BORDER_REFLECT)


def raw_flow(photo, render, valid):
    """(displacement photo -> render, where it can be trusted)."""
    a, b = normalised(photo, valid), normalised(render, valid)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    fwd, back = dis.calc(a, b, None), dis.calc(b, a, None)
    error = np.linalg.norm(fwd + warp(back, fwd, cv2.INTER_LINEAR), axis=-1)
    texture = np.abs(a.astype(np.float32) - 128) > 15
    return fwd, valid & texture & (error < 1.0) & (np.linalg.norm(fwd, axis=-1) < MAX_SHIFT)


def smooth_flow(flow, conf):
    """Confidence-weighted blur of the displacement; wider where there is nothing to go by."""
    m = conf.astype(np.float32)
    levels = []
    for sigma in (FLOW_SIGMA, WIDE_SIGMA):
        num = np.dstack([blur(flow[..., k] * m, sigma) for k in (0, 1)])
        den = blur(m, sigma)
        levels.append((num / np.maximum(den, 1e-6)[..., None], den))
    (near, d_near), (far, d_far) = levels
    far = far * np.clip(d_far / 0.02, 0, 1)[..., None]
    w = np.clip(d_near / 0.05, 0, 1)[..., None]
    return (near * w + far * (1 - w)).astype(np.float32)


def colour_gain(photo, render, valid):
    """Per-channel linear gain photo / render, smooth over about GAIN_SIGMA."""
    p, r = to_linear(photo), to_linear(render)
    m = (valid & (photo.max(-1) < 252) & (render.max(-1) < 252)).astype(np.float32)[..., None]
    gains = []
    for sigma in (GAIN_SIGMA, WIDE_SIGMA):
        gains.append(((blur(p * m, sigma) + 1e-4) / (blur(r * m, sigma) + 1e-4), blur(m[..., 0], sigma)))
    (near, w_near), (far, _) = gains
    w = np.clip(w_near / 0.15, 0, 1)[..., None]
    return np.clip(near * w + far * (1 - w), 0.35, 2.8).astype(np.float32)


def disagreement(photo, render):
    """Different structure or colour at the scale of a small hold: something moved or is wrong."""
    gp, gr = (blur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), 1.0) for x in (photo, render))
    ma, mb = blur(gp, 5), blur(gr, 5)
    va, vb = blur(gp * gp, 5) - ma * ma, blur(gr * gr, 5) - mb * mb
    ncc = (blur(gp * gr, 5) - ma * mb) / np.sqrt(np.maximum(va, 4) * np.maximum(vb, 4))
    lab_p, lab_r = (cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(np.float32) for x in (photo, render))
    colour = blur(np.linalg.norm(lab_p - lab_r, axis=-1), 5)
    return ((blur(ncc, 3) < NCC_MIN) & (np.sqrt(np.maximum(va, 0)) > 7)) | (colour > COLOUR_MAX)


def trust(photo, render, wall, good, ratio):
    """(alpha (0..1) of the render over the photo, why it is not there: viewer_coverage.REASONS)."""
    data = wall & (good > 0.9) & (ratio >= MIN_RATIO)
    bad = (disagreement(photo, render) & data).astype(np.uint8)
    bad = cv2.dilate(cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((11, 11), np.uint8))
    keep = cv2.morphologyEx((data & (bad == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(keep)
    keep = np.isin(comp, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > MIN_PIECE])
    inner = cv2.erode(keep.astype(np.uint8), np.ones((5, 5), np.uint8))
    alpha = np.minimum(blur(inner.astype(np.float32), 2.5), keep).astype(np.float32)
    return alpha, viewer_coverage.reasons(alpha, good > 0.9, ratio >= MIN_RATIO, bad > 0)


def fit(photo, render2x, wall, good2x, ratio2x) -> dict:
    """{flow, gain, alpha, why} at the photo's size from the 2x render and its quality."""
    size = (photo.shape[1], photo.shape[0])
    render = cv2.resize(render2x, size, interpolation=cv2.INTER_AREA)
    good = cv2.resize(good2x, size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    ratio = cv2.resize(ratio2x, size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 32
    valid = wall & (good > 0.9)
    rough = to_srgb(to_linear(render) * colour_gain(photo, render, valid))
    flow = smooth_flow(*raw_flow(photo, rough, valid))
    moved = warp(render, flow)
    gain = colour_gain(photo, moved, valid)
    alpha, why = trust(photo, to_srgb(to_linear(moved) * gain), wall, warp(good, flow, cv2.INTER_LINEAR),
                       warp(ratio, flow, cv2.INTER_LINEAR))
    return {"flow": flow, "gain": gain, "alpha": alpha, "why": why}
