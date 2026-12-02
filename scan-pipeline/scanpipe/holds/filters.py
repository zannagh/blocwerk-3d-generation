"""Which detections stay, and what happens to small ones."""

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import votes
from .evidence import measure
from .heightmap import smooth_relief


@dataclass
class Rules:
    """Thresholds, picked on scan 3 of one wall and checked on scan 2 (see the pull request)."""

    gap_share: float = 0.25  # drop when more of the circle than this is foreign or unseen...
    gap_conf: float = 0.9  # ...unless the detector is this sure,
    gap_half_mm: float = 15.0  # the box is at least this big
    gap_limit: float = 0.6  # and foreign plus unseen stay under this
    flat_mm: float = 8.0  # drop what rises less than this
    small_mm: float = 15.0  # half-size under this: a screw, or a screw on a hold
    bump_mm: float = 10.0  # a bump is surface this far above the base
    bump_min_mm2: float = 400.0
    outline_min_mm2: float = 150.0
    merge_share: float = 0.9  # detections of different panels this close (share of the larger half-size) are one hold
    min_views: int = 0  # over 0: keep a hold only when this many images show it (replaces the merge; see votes.py)
    min_support: float = 0.0  # over 0: instead, keep a hold when its confidences, summed over images, reach this
    weights: dict = field(default_factory=dict)  # image name -> factor on its confidences in that sum (default 1)
    vote_share: float = 0.8  # as merge_share, for the votes
    vote_size_ratio: float = 0.35  # smaller over larger half-size, at least this to be the same hold


def on_wall(d, rules: Rules) -> bool:
    e = d.evidence
    if e.foreign <= rules.gap_share and e.missing <= rules.gap_share:
        return True
    return d.conf >= rules.gap_conf and d.half >= rules.gap_half_mm and e.foreign + e.missing < rules.gap_limit


def raised(d, rules: Rules) -> bool:
    """Too little surface to measure a rise (None) does not pass: it is not evidence of a hold."""
    return d.evidence.rise is not None and d.evidence.rise >= rules.flat_mm


def bump_labels(hm, rules: Rules) -> np.ndarray:
    relief = smooth_relief(hm)
    mask = cv2.morphologyEx((relief > rules.bump_mm).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return cv2.connectedComponents(mask)[1]


def bump_around(hm, labels, d, big, label):
    """Facet coordinates of the bump near a small detection that no bigger detection (of any panel) covers."""
    x, y = (int(v) for v in hm.xy(d.a, d.b))
    x0, y0 = max(0, x - 60), max(0, y - 60)
    rows, cols = np.nonzero(labels[y0:y + 61, x0:x + 61] == label)
    a, b = hm.ab(cols + x0, rows + y0)
    free = np.ones(len(a), bool)
    for g in big:
        free &= np.hypot(a - g.a, b - g.b) > g.half
    return a[free], b[free]


def grow(hm, d, big, labels, rules: Rules):
    """A lone screw becomes the bump it sits on: (bump label, new detection), or None when there is no such bump."""
    x, y = (int(v) for v in hm.xy(d.a, d.b))
    near = labels[max(0, y - 6):y + 7, max(0, x - 6):x + 7]
    label = int(near.max()) if near.size else 0
    if label == 0 or any(np.hypot(g.a - d.a, g.b - d.b) < g.half for g in big):
        return None
    a, b = bump_around(hm, labels, d, big, label)
    if len(a) * hm.cell ** 2 < rules.bump_min_mm2:
        return None
    half = float(max(np.ptp(a), np.ptp(b)) / 2)
    new = replace(d, a=float(a.mean()), b=float(b.mean()), half=half, grown=True)
    if np.hypot(new.a - d.a, new.b - d.b) > half:
        return None
    new.evidence = measure(hm, new)
    return label, new


def keep_or_grow(hm, dets, rules: Rules):
    """Big detections stay; small ones grow to their bump (once per bump and panel) or go. A bump that a big
    detection of any panel covers is that hold: a screw seen elsewhere than the hold's own panel does not grow."""
    big = [d for d in dets if d.half >= rules.small_mm]
    labels = bump_labels(hm, rules)
    out, used = list(big), set()
    for d in sorted((d for d in dets if d.half < rules.small_mm), key=lambda d: -d.conf):
        grown = grow(hm, d, big, labels, rules)
        if grown and (grown[0], d.panel) not in used:
            used.add((grown[0], d.panel))
            out.append(grown[1])
    return out


def merge(dets, rules: Rules):
    """One detection per hold across panels: the most confident one. Detections of one panel are never merged."""
    kept = []
    for d in sorted(dets, key=lambda d: -d.conf):
        if not any(k.panel != d.panel
                   and np.hypot(k.a - d.a, k.b - d.b) < rules.merge_share * max(k.half, d.half) for k in kept):
            kept.append(d)
    return kept


def apply(hm, dets, rules: Rules):
    for d in dets:
        d.evidence = measure(hm, d)
    kept = [d for d in dets if on_wall(d, rules) and raised(d, rules)]
    if rules.min_views <= 0 and rules.min_support <= 0:
        return merge(keep_or_grow(hm, kept, rules), rules)
    grown = [g for panel in sorted({d.panel for d in kept})
             for g in keep_or_grow(hm, [d for d in kept if d.panel == panel], rules)]  # each image on its own
    if rules.min_support > 0:
        return votes.supported(grown, rules)
    return votes.agreed(grown, rules, rules.min_views)
