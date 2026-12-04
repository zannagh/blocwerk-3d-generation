"""ortho_render's per-tile view choice and blend, but each keyframe is sampled only around the pixels it serves: a
perspective render has dozens of candidates per tile, so projecting the whole tile into each wastes time and memory."""

import cv2
import numpy as np

from .ortho_render import sample_view

MARGIN = 48  # px of context around a view's pixels for the multi-band blend


def box_of(mask):
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    return (slice(max(ys[0] - MARGIN, 0), min(ys[-1] + MARGIN + 1, mask.shape[0])),
            slice(max(xs[0] - MARGIN, 0), min(xs[-1] + MARGIN + 1, mask.shape[1])))


def sample_boxes(views, depth, cache, order, X, nrm, gains):
    """view -> (box, image, unoccluded, in frame), over the box of the cells that list the view."""
    out = {}
    for j in np.unique(order[order >= 0]):
        box = box_of((order == j).any(-1))
        ok, img, inside = sample_view(views, depth, cache, int(j), X[box], nrm[box], gains.get(int(j), 1.0), {})
        out[int(j)] = (box, img, ok, inside)
    return out


def assign(label, order, samples, which):
    """Gives unlabelled pixels the first listed view whose mask `which` (2 unoccluded, 3 in frame) holds there."""
    taken = np.zeros(label.shape, bool)
    for k in range(order.shape[-1]):
        need = (label < 0) & (order[..., k] >= 0)
        for j in np.unique(order[..., k][need]):
            box = samples[int(j)][0]
            sel = (need & (order[..., k] == j))[box]
            hit = sel & samples[int(j)][which]
            label[box][hit] = j
            taken[box] |= hit
    return taken


def tile_views(views, depth, cache, X, nrm, order, gains):
    """(label per pixel, fallback mask, samples) as ortho_render.tile_views decides them."""
    label = np.full(X.shape[:2], -1, np.int32)
    samples = sample_boxes(views, depth, cache, order, X, nrm, gains)
    assign(label, order, samples, 2)
    fallback = assign(label, order, samples, 3)
    return label, fallback, samples


def blend(label, samples):
    used = [int(j) for j in np.unique(label) if j >= 0]
    out = np.zeros((*label.shape, 3), np.uint8)
    if not used:
        return out
    if len(used) == 1:
        box, img = samples[used[0]][:2]
        out[box] = img
    else:
        blender = cv2.detail_MultiBandBlender(0, 5)
        blender.prepare((0, 0, label.shape[1], label.shape[0]))
        for j in used:
            box, img = samples[j][:2]
            blender.feed(img.astype(np.int16), (label[box] == j).astype(np.uint8) * 255, (box[1].start, box[0].start))
        out = np.clip(blender.blend(None, None)[0], 0, 255).astype(np.uint8)
    out[label < 0] = 0
    return out
