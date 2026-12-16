"""The facets' ICP placement that placing by holds starts from, and the checks it must pass: the holds fix the
position along the wall but keep this size, and their own left-out numbers cannot see a wrong size. So a failed or
cut-short ICP is a refusal, never a placement at the model's own size 1.0.

The holds cannot check the size: on scan 3, starts at the model's 1.0 and at 0.98367 were placed with the holds' own
left-out numbers at 7.5 / 11.1 and 7.2 / 11.1 mm while the sheets were 29 and 48 mm (p90) off. So the size is guarded
here, from the scan's surfaces alone.

Size bound: the scan's size (LiDAR) against the wall model's was 0.992, 0.997 and 0.994 on scans 1-3 (0.3-0.8 % off),
and the size-free ICP of scan 3 matched the markers' 0.99431 to 0.003 %. 1.0 % leaves room above the largest seen and
refuses the failure seen on scan 3's data: without the sidewall the ICP size falls to 0.98367 (1.6 % off).

Two surfaces facing each other pin the size (their distance); planes that all meet in one point do not (a size-free
point-to-plane ICP may shrink towards it). On scan 3 the sidewall and the far closing panel face each other 6.3 m
apart; without the sidewall's points the size falls to 0.98367. Such a pair of opposing facets (normals within
OPPOSING_DEG, MIN_APART_M apart), each with MIN_SEEN of its points and at least MIN_SEEN_POINTS paired within
SEEN_REACH (scan 3: sidewall 48 %, closing panel 9 %), pins the size.

Without such a pair the size is taken only from a well converged ICP, and the placement says `size_unpinned`. Scans 1
and 2 saw under 2 % of the closing panel, and their sizes were within 0.06 % of the markers'. Convergence is read from
the rigid fit (facet_fit: share of model points with a partner within 3 cm, and their RMSE): 0.634 / 1.26 cm on scan 1,
0.673 / 1.30 cm on scan 2, 0.609 / 1.16 cm and 0.688 / 1.37 cm on scan 3 (stored cloud, mesh). No badly converged
scan has been seen, so MIN_FITNESS and MAX_RMSE_CM leave a margin around these; they are not a measured boundary.
An unpinned size that is wrong by less than MAX_SIZE_OFF is not noticed.

The bound is a report, not a refusal: the scan's own (LiDAR) size is the reference, and a stored model from rough
numbers may be centimetres off. Placement goes ahead at the scan's size and the difference goes into the result
(`size_off_model`). Without an opposing pair a size beyond the bound is also `size_unconfirmed`: nothing confirms it,
and scan 3 without its sidewall gave 0.98367 while the sheets said 0.99431. Only a size that collapsed or blew up
(beyond DEGENERATE_SIZE_OFF; with nothing facing the side wall the synthetic wall shrinks to size 0) is refused.

A model made from a scan (`scaleSource: lidar`) already has the scan's size: later scans keep its size 1.0 (a rigid
ICP), because one panel and a kickboard meet in a line and cannot pin a size. The size-free ICP still runs, and its
size is reported as a check of the scan; the limits on taking a size (convergence, collapse) do not apply to it.

How far the size moves when one facet is left out is reported (`start_scale_without_facet`), not judged: on scan 3
the sidewall alone moves it 1.07 % and every other facet under 0.07 %, so a bound there would refuse that good scan.
"""

import numpy as np
from scipy.spatial import cKDTree

from .. import facet_fit
from . import icp
from .refusal import PlacementRefused, require
from .similarity import parts

MAX_SIZE_OFF = 0.010  # reported beyond this, not refused
DEGENERATE_SIZE_OFF = 0.5
OPPOSING_DEG, MIN_APART_M = 25.0, 1.0
SEEN_REACH, MIN_SEEN, MIN_SEEN_POINTS = 0.02, 0.05, 200
MIN_FITNESS, MAX_RMSE_CM = 0.50, 1.5


def seen_share(facets, points, normals, M) -> dict:
    """{facet id: (share, count) of its model points (2 cm grid) with a partner on the scan within SEEN_REACH}."""
    tree, out = cKDTree(points), {}
    for f in facets:
        p, n = facet_fit.model_cloud([f], 0.02)
        ok = icp.pairs(p, n, tree, normals, M, SEEN_REACH)[3]
        out[f.fid] = (round(float(ok.mean()), 3) if len(ok) else 0.0, int(ok.sum()))
    return out


def opposing_seen(facets, seen: dict) -> list[list[str]]:
    """Pairs of facets that face each other, far enough apart, both found on the scan."""
    found = [f for f in facets if seen[f.fid][0] >= MIN_SEEN and seen[f.fid][1] >= MIN_SEEN_POINTS]
    limit = -np.cos(np.radians(OPPOSING_DEG))
    return [[f.fid, g.fid] for i, f in enumerate(found) for g in found[i + 1:]
            if f.n @ g.n < limit and abs((g.origin - f.origin) @ f.n) >= MIN_APART_M]


def converged(rigid_numbers: dict) -> bool:
    """Whether the rigid fit is good enough to take the ICP's size where no opposing pair pins it."""
    return (rigid_numbers.get("icp_fitness", 0.0) >= MIN_FITNESS
            and rigid_numbers.get("icp_rmse_cm", np.inf) <= MAX_RMSE_CM)


def checked(rigid: np.ndarray, rigid_numbers: dict, facets, points, normals,
            keep_size: bool = False) -> tuple[np.ndarray, dict]:
    """(the ICP placement, numbers) from the rigid one, or PlacementRefused. Size-free, unless `keep_size`: then the
    model's own size 1.0, and the size-free ICP's size is only reported."""
    p, n = facet_fit.model_cloud(facets, 0.02)
    stats = {}
    M = icp.match(p, n, points, normals, rigid, stats)
    size = parts(M)[0]
    numbers = {**{f"start_{k}": v for k, v in rigid_numbers.items()}, "start_icp_steps": stats["steps"],
               "start_icp_stopped": stats["stopped"], "start_scale": round(size, 5), "size_kept": keep_size,
               "start_scale_without_facet": without_each(facets, points, normals, rigid) if len(facets) > 1 else {}}
    seen = seen_share(facets, points, normals, M)
    pairs = opposing_seen(facets, seen)
    off = abs(size - 1) > MAX_SIZE_OFF
    numbers.update({"start_seen_share": {k: v[0] for k, v in seen.items()}, "start_opposing_facets": pairs,
                    "size_unpinned": not pairs, "size_off_model": off,
                    "size_unconfirmed": off and not pairs and not keep_size})
    require([(bool(pairs) or keep_size or converged(rigid_numbers), "no two facets that face each other were both found on the "
              f"scan, and the facets' ICP is too poor to take its size without them: fitness "
              f"{rigid_numbers.get('icp_fitness')} (at least {MIN_FITNESS:.2f}), inlier RMSE "
              f"{rigid_numbers.get('icp_rmse_cm')} cm (at most {MAX_RMSE_CM})"),
             (not stats["stopped"], f"the facets' ICP found only {stats.get('pairs_when_stopped')} pairs on the scanned "
              f"surface (limit {icp.MIN_PAIRS}): no size to place by holds"),
             (keep_size or abs(size - 1) <= DEGENERATE_SIZE_OFF, f"the facets' ICP did not converge: its size is "
              f"{size:.3f} times the wall model's (a scan of the wall would be within {DEGENERATE_SIZE_OFF:.0%})")],
            numbers)
    if keep_size:
        return icp.match(p, n, points, normals, rigid, scale=False), numbers
    return M, numbers


def without_each(facets, points, normals, rigid) -> dict:
    """{facet id: the ICP size with that facet left out}: which facets the size rests on."""
    out = {}
    for f in facets:
        p, n = facet_fit.model_cloud([g for g in facets if g.fid != f.fid], 0.02)
        out[f.fid] = round(parts(icp.match(p, n, points, normals, rigid))[0], 5)
    return out


def rigid_or_refused(fit, *args) -> tuple[np.ndarray, dict]:
    """facet_fit's rigid placement; its failure (too little of the wall found) is a refusal."""
    try:
        return fit(*args)
    except RuntimeError as error:
        raise PlacementRefused([f"the facets could not be placed on the scanned surface: {error}"], {}) from error
