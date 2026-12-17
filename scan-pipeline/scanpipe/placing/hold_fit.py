"""Places the wall model in a scan by its known holds instead of marker sheets.

Starts from the facets' ICP placement (planes and angles right, but it slides along a wide flat wall), finds the holds
in the scan's relief per facet, finds the slide along the main wall that most holds agree on, pairs holds, and refits
the similarity on holds (along the facets) and planes together; then pairs again with the better placement. Judged
like the marker fit: every hold's error under a fit that left it out, in the plane of its facet, on the main wall.
"""

from dataclasses import dataclass

import numpy as np

from ..facet_fit import model_cloud
from ..facets import Facet, facets_of
from . import hold_match, hold_refine, hold_relief
from .known_holds import KnownHolds
from .marker_fit import main_facets
from .refusal import require
from .similarity import apply, inverse, parts

MIN_KNOWN, MIN_KNOWN_MAIN = 12, 8  # holds with a facet position the wall must have
MIN_MATCHED, MIN_MATCHED_MAIN = 12, 8  # holds found again in the scan
MIN_MATCHED_SHARE = 0.10  # of the main wall's known holds, below: a warning. A reset wall matches by chance: 53
# holds per m^2 (a home wall) in a 12 mm gate give 2.4 %; scan 3 matched 19 % (the relief shows about 2/3 of the
# holds, positions scatter about 10 mm)
MIN_VOTES, MIN_LEAD = 6.0, 1.5  # support of the main wall's slide, and its lead over another slide
MEDIAN_MM, P90_MM = 8.0, 15.0  # left-out holds in plane on the main wall, above: a warning
MIN_SPREAD_M = 0.5
FIRST_GATE, GATE = 0.015, 0.012  # m: pairing after the vote, then after each refit
REPAIRS = 3
MODEL_STEP = 0.02


@dataclass
class Scan:
    """The scan's surface: dense points for the relief, thinned points with normals for the planes (scan world)."""
    dense: np.ndarray
    points: np.ndarray
    normals: np.ndarray


@dataclass
class FoundHolds:
    facet: np.ndarray  # index into facets per found hold
    Q: np.ndarray  # (k, 3) scan world
    area: np.ndarray


def find_holds(facets, used: set[str], scan: Scan, M0) -> FoundHolds:
    """Holds in the scan's relief on the facets that have known holds, as world points on the wall behind them."""
    model = apply(inverse(M0), scan.dense)
    facet, Q, area = [], [], []
    for k, f in enumerate(facets):
        if f.fid not in used:
            continue
        found = hold_relief.find(model, f)
        facet.append(np.full(len(found.area), k))
        Q.append(apply(M0, f.point(found.ab[:, 0], found.ab[:, 1]) + found.base[:, None] * f.n))
        area.append(found.area)
    if not facet:
        return FoundHolds(np.zeros(0, int), np.zeros((0, 3)), np.zeros(0))
    return FoundHolds(np.concatenate(facet), np.concatenate(Q).reshape(-1, 3), np.concatenate(area))


def known_points(known: KnownHolds, facets) -> tuple[np.ndarray, np.ndarray]:
    """(facet index per known hold, -1 when not on a facet; its centre in model metres)."""
    index = {f.fid: k for k, f in enumerate(facets)}
    k = np.array([index.get(f, -1) for f in known.facet], int)
    P = np.array([facets[i].point(*known.ab[n]) if i >= 0 else np.zeros(3) for n, i in enumerate(k)]).reshape(-1, 3)
    return k, P


def on_facet(f: Facet, X) -> np.ndarray:
    a, b, _ = f.to_abn(X)
    return np.c_[a, b]


def main_slide(facets, main: set[str], kf, P, found: FoundHolds, M0, numbers) -> np.ndarray:
    """The shift (model metres, 3D) along the main wall that most of its holds agree on."""
    ref = next(f for f in facets if f.fid in main)
    mains = [k for k, f in enumerate(facets) if f.fid in main]
    known_ab = on_facet(ref, P[np.isin(kf, mains)])
    found_ab = on_facet(ref, apply(inverse(M0), found.Q[np.isin(found.facet, mains)]))
    s, support, rival = hold_match.shift(known_ab, found_ab)
    numbers.update({"slide_mm": (s * 1000).round(1).tolist(), "slide_support": round(support, 1),
                    "slide_rival": round(rival, 1), "holds_found_in_scan": int(len(found.Q))})
    require([(support >= MIN_VOTES, f"the holds found in the scan do not line up with the wall's holds anywhere "
              f"(best slide carried by {support:.1f} holds, limit {MIN_VOTES:.0f})"),
             (support >= MIN_LEAD * rival, f"two slides along the wall fit the holds almost as well "
              f"({rival:.1f} against {support:.1f} holds)")], numbers)
    return s[0] * ref.u + s[1] * ref.v


def pair_all(facets, known: KnownHolds, kf, P, found: FoundHolds, M, offset, gate) -> np.ndarray:
    """(m, 2) pairs (known index, found index), facet by facet; known positions moved by `offset` (model metres)."""
    model_found = apply(inverse(M), found.Q)
    out = []
    for k, f in enumerate(facets):
        ki, fi = np.flatnonzero(kf == k), np.flatnonzero(found.facet == k)
        p = hold_match.pairs(on_facet(f, P[ki] + offset), on_facet(f, model_found[fi]), gate,
                             known.size[ki], found.area[fi])
        out.append(np.c_[ki[p[:, 0]], fi[p[:, 1]]])
    return np.concatenate(out).astype(int) if out else np.zeros((0, 2), int)


def matched(facets, kf, P, found: FoundHolds, pairs) -> hold_refine.Holds:
    f = [facets[k] for k in kf[pairs[:, 0]]]
    return hold_refine.Holds(P[pairs[:, 0]], found.Q[pairs[:, 1]], np.array([x.u for x in f]).reshape(-1, 3),
                             np.array([x.v for x in f]).reshape(-1, 3))


def slid(M0, offset) -> np.ndarray:
    """The start moved by the slide: known positions now meet the found ones. The pose before any refit."""
    M = M0.copy()
    M[:3, 3] += M0[:3, :3] @ offset
    return M


def align(facets, known, kf, P, found, surface, M0, offset, scale=True) -> tuple[np.ndarray, np.ndarray]:
    """(placement, final pairs): pair after the slide, refit, and pair again."""
    pairs = pair_all(facets, known, kf, P, found, M0, offset, FIRST_GATE)
    M = slid(M0, offset)
    for _ in range(REPAIRS):
        if len(pairs) < 3:
            break
        M = hold_refine.refine(M, surface, matched(facets, kf, P, found, pairs), scale=scale)
        pairs = pair_all(facets, known, kf, P, found, M, np.zeros(3), GATE)
    return M, pairs


def spread_m(X) -> list[float]:
    if len(X) < 3:
        return [0.0, 0.0]
    return (np.linalg.svd(X - X.mean(0), compute_uv=False)[:2] / np.sqrt(len(X))).round(2).tolist()


def judge(M, M0, cold, surface, holds, on_main, numbers, scale=True) -> dict:
    """Own numbers: left-out errors from folds that start cold (`cold`, the pose before any refit), the fit's
    residuals, the spread of the matched holds, and the size the holds alone would give."""
    e = np.linalg.norm(hold_refine.left_out(cold, surface, holds, scale), axis=1) * 1000
    r = np.linalg.norm(hold_refine.in_plane(holds, M), axis=1) * 1000
    main_e = e[on_main] if on_main.any() else np.array([999.0])
    moved = np.linalg.norm(apply(M, holds.P) - apply(M0, holds.P), axis=1) * 1000 if len(holds) else np.zeros(1)
    numbers.update({"left_out_in_plane_mm_p50_p90_max": np.percentile(main_e, [50, 90, 100]).round(1).tolist(),
                    "left_out_in_plane_all_mm_p50_p90": np.percentile(e, [50, 90]).round(1).tolist() if len(e) else [],
                    "fit_in_plane_mm_p50_p90": np.percentile(r, [50, 90]).round(1).tolist() if len(r) else [],
                    "main_spread_m": spread_m(holds.P[on_main]), "scale": round(parts(M)[0], 5),
                    "moved_from_icp_start_mm_p50_max": [round(float(np.median(moved)), 1), round(float(moved.max()), 1)]})
    if not scale:  # reported only: holds paired under a wrong size cannot show it (scan 3: a start at 1.0 refits to
        # 0.99823, 0.18 % off, while its sheets were 29 mm off); the size comes from the facets' ICP and is checked
        # there (start.py: refused beyond 1 % off the stored model; kept at 1.0 on a model made from a scan)
        free = parts(hold_refine.refine(M, surface, holds, scale=True))[0]
        numbers.update({"scale_holds_free": round(free, 5),
                        "scale_holds_vs_kept_pct": round(abs(free / parts(M)[0] - 1) * 100, 3)})
    return numbers


def decide(n: dict) -> list[str]:
    """Too few holds found again is a refusal: there is nothing to place by. The quality limits are warnings (codes,
    see accuracy.WARNINGS); the left-out error feeds the accuracy figure instead of refusing."""
    require([(n["holds_matched"] >= MIN_MATCHED, f"only {n['holds_matched']} holds found again in the scan "
              f"(limit {MIN_MATCHED})"),
             (n["main_holds_matched"] >= MIN_MATCHED_MAIN, f"only {n['main_holds_matched']} holds of the main wall found "
              f"again (limit {MIN_MATCHED_MAIN})")], n)
    p50, p90, _ = n["left_out_in_plane_mm_p50_p90_max"]
    soft = [(n["main_matched_share"] < MIN_MATCHED_SHARE, "few-holds-found"),
            (min(n["main_spread_m"]) < MIN_SPREAD_M, "holds-in-one-line"),
            (p50 > MEDIAN_MM or p90 > P90_MM, "left-out-high")]
    return [code for failed, code in soft if failed]


def fit(doc: dict, known: KnownHolds, scan: Scan, M0: np.ndarray, scale: bool = False) -> tuple[np.ndarray, dict]:
    """(model metres to scan world, numbers with `warnings`), or PlacementRefused. M0: the facets' ICP placement with
    its size.

    The size stays M0's unless `scale`: the holds then fix position and turn only. On scan 3 the size-free ICP had the
    markers' size to 0.003 %, while holds pulled it 0.2 % off (their stored positions carry a few mm of offset that
    varies over the wall), which alone took the main wall's sheets from 5.7 / 9.1 mm to 10.7 / 13.9 mm (p50 / p90)."""
    facets = facets_of(doc)
    main, _ = main_facets(doc)
    kf, P = known_points(known, facets)
    on_main_known = np.array([facets[k].fid in main if k >= 0 else False for k in kf], bool)
    numbers = {"holds_known": len(known), "holds_known_on_facets": int((kf >= 0).sum()),
               "main_holds_known": int(on_main_known.sum()), "holds_generation": known.generation}
    require([(numbers["holds_known_on_facets"] >= MIN_KNOWN, f"the wall has only {numbers['holds_known_on_facets']} "
              f"holds with a position on its facets (limit {MIN_KNOWN}): place by markers"),
             (numbers["main_holds_known"] >= MIN_KNOWN_MAIN, f"the main wall has only {numbers['main_holds_known']} "
              f"holds with a position (limit {MIN_KNOWN_MAIN}): place by markers")], numbers)
    found = find_holds(facets, {facets[k].fid for k in kf[kf >= 0]}, scan, M0)
    surface = hold_refine.Surface(*model_cloud(facets, MODEL_STEP), scan.points, scan.normals)
    offset = main_slide(facets, main, kf, P, found, M0, numbers)
    M, pairs = align(facets, known, kf, P, found, surface, M0, offset, scale)
    cold = slid(M0, offset)
    on_main = on_main_known[pairs[:, 0]]
    numbers.update({"holds_matched": int(len(pairs)), "main_holds_matched": int(on_main.sum()),
                    "main_matched_share": round(float(on_main.sum() / max(on_main_known.sum(), 1)), 3),
                    "holds_matched_per_facet": {f.fid: int((kf[pairs[:, 0]] == k).sum()) for k, f in enumerate(facets)}})
    require([(len(pairs) >= MIN_MATCHED, f"only {len(pairs)} holds found again in the scan (limit {MIN_MATCHED})")],
            numbers)
    judge(M, M0, cold, surface, matched(facets, kf, P, found, pairs), on_main, numbers, scale)
    numbers["warnings"] = decide(numbers)
    return M, numbers
