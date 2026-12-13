"""A wall's hold calibration: per facet, how far a scan's relief puts the holds from their stored positions, measured
once on a scan placed by markers. Stored hold positions come from panel photos; on The Attic's main wall they sit
(-3, +7) mm from the holds' bodies in the scan, the same in both panels and whatever the hold's protrusion, so a
constant per facet is what can be learnt. Facets with too few holds found again get no offset.
"""

import numpy as np
from scipy.spatial import cKDTree

from ..facets import facets_of
from . import hold_relief
from .known_holds import KnownHolds
from .similarity import apply, inverse

GATE = 0.025  # m: wide enough for the offset itself plus the holds' scatter
MIN_PAIRS = 30


def pairs_mm(known_ab, found_ab) -> np.ndarray:
    """(n, 2) found minus known, in mm, for holds that are each other's nearest within GATE."""
    if len(known_ab) == 0 or len(found_ab) == 0:
        return np.zeros((0, 2))
    d, j = cKDTree(found_ab).query(known_ab, distance_upper_bound=GATE)
    _, back = cKDTree(known_ab).query(found_ab, distance_upper_bound=GATE)
    i = np.flatnonzero(np.isfinite(d))
    i = i[back[j[i]] == i]
    return (found_ab[j[i]] - known_ab[i]) * 1000


def learn(doc: dict, known: KnownHolds, points_world, M_markers) -> dict:
    """{"offsetsMm": {facet: [da, db]}, "facets": {facet: {"pairs", "madMm"}}} from a scan placed by markers.
    `known` must be the stored positions without offsets."""
    model = apply(inverse(M_markers), points_world)
    offsets, facets = {}, {}
    for f in facets_of(doc):
        on = known.on(f.fid)
        if len(on) == 0:
            continue
        d = pairs_mm(known.ab[on], hold_relief.find(model, f).ab)
        med = np.median(d, 0) if len(d) else np.zeros(2)
        facets[f.fid] = {"pairs": int(len(d)), "madMm": np.median(np.abs(d - med), 0).round(1).tolist() if len(d) else None}
        if len(d) >= MIN_PAIRS:
            offsets[f.fid] = med.round(1).tolist()
    return {"offsetsMm": offsets, "facets": facets}
