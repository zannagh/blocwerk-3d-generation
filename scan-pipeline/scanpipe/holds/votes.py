"""One hold per group of detections that agree across images (an alternative to filters.merge)."""

import numpy as np


def same_hold(a, b, rules) -> bool:
    """Close together and of similar size, so a small hold beside a big one stays its own hold."""
    small, large = sorted((a.half, b.half))
    return np.hypot(a.a - b.a, a.b - b.b) < rules.vote_share * large and small >= rules.vote_size_ratio * large


def groups(dets, rules) -> list[list]:
    """Groups around the most confident detection, which comes first in its group."""
    out: list[list] = []
    for d in sorted(dets, key=lambda d: -d.conf):
        home = next((g for g in out if same_hold(g[0], d, rules)), None)
        if home is None:
            out.append([d])
        else:
            home.append(d)
    return out


def agreed(dets, rules, min_views: int) -> list:
    """The most confident detection of each group found in at least `min_views` different images (`panel`)."""
    return [g[0] for g in groups(dets, rules) if len({d.panel for d in g}) >= min_views]


def support(group, weights: dict) -> float:
    """The group's best confidence in each image, times that image's weight (1 unless given), added up."""
    best: dict = {}
    for d in group:
        best[d.panel] = max(best.get(d.panel, 0.0), d.conf)
    return sum(weights.get(panel, 1.0) * conf for panel, conf in best.items())


def supported(dets, rules) -> list:
    """The most confident detection of each group whose support reaches `rules.min_support`."""
    return [g[0] for g in groups(dets, rules) if support(g, rules.weights) >= rules.min_support]
