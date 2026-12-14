"""Variants of the hold placement on a stored marker-placed result, against the stored marker placement.

    python -m scanpipe.evaluation.placement_variants --stored <result folder> --model <model json>
        --holds <csv or json> --result <new folder>

Inputs as for stored_compare. Variants: the size free or kept (the ICP's, or the model's own 1.0), and with a per-facet
calibration of the hold positions learnt from this very scan's marker placement (in-sample: an upper bound) or from
the left half of its main wall only (the right half then checks it). Writes variants.json and table.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..findfacets import planes
from ..placing import hold_calibration, hold_fit, known_holds, marker_fit
from ..placing.reference import CLOUD_CELL
from ..placing.refusal import PlacementRefused
from ..placing.similarity import parts
from .placement_metrics import compare, corners_placed, table
from .stored_compare import cameras, load_holds, scan_world, starts

RELIEF_POINTS = 4000000


def with_offsets(holds: known_holds.KnownHolds, offsets_mm: dict) -> known_holds.KnownHolds:
    ab = holds.ab.copy()
    for k, f in enumerate(holds.facet):
        if f in offsets_mm:
            ab[k] += np.array(offsets_mm[f]) / 1000
    return known_holds.KnownHolds(holds.ids, holds.facet, ab, holds.size, holds.generation, holds.skipped,
                                  {f: tuple(np.array(v) / 1000) for f, v in offsets_mm.items()})


def left_half(holds: known_holds.KnownHolds, main_id: str, a_mid: float) -> known_holds.KnownHolds:
    keep = (holds.facet != main_id) | (holds.ab[:, 0] < a_mid)
    return known_holds.KnownHolds([i for i, k in zip(holds.ids, keep) if k], holds.facet[keep], holds.ab[keep],
                                  holds.size[keep], holds.generation, holds.skipped)


def place(doc, holds, scan, start, scale) -> tuple[np.ndarray | None, dict]:
    try:
        M, n = hold_fit.fit(doc, holds, scan, start, scale=scale)
        return M, {"placed": True, **n}
    except PlacementRefused as refused:
        return None, {"placed": False, "reasons": refused.reasons, **refused.numbers}


def rigid_at(M: np.ndarray, size: float) -> np.ndarray:
    """M with its size set to `size` (about the origin of the model; ICP and holds move it after)."""
    s, R, t = parts(M)
    out = M.copy()
    out[:3, :3] = size * R
    return out


def variants(doc, holds, scan, rigid, sized, M_mark, points):
    main = marker_fit.main_facet(doc)
    learnt = hold_calibration.learn(doc, holds, points, M_mark)
    half = hold_calibration.learn(doc, left_half(holds, main.fid, (main.a0 + main.a1) / 2), points, M_mark)
    runs = {"holds, size free": (holds, sized, True),
            "holds, size kept (ICP's)": (holds, sized, False),
            "holds, size kept (model's 1.0)": (holds, rigid_at(sized, 1.0), False),
            "holds + calibration, size free": (with_offsets(holds, learnt["offsetsMm"]), sized, True),
            "holds + calibration, size kept": (with_offsets(holds, learnt["offsetsMm"]), sized, False),
            "holds + left-half calibration, size kept": (with_offsets(holds, half["offsetsMm"]), sized, False)}
    out = {}
    for name, (h, start, scale) in runs.items():
        out[name] = place(doc, h, scan, start, scale)
    return out, {"in_sample": learnt, "left_half": half}


def run(args) -> dict:
    args.result.mkdir(parents=True, exist_ok=False)
    doc = marker_fit.load_document(args.model)
    holds = load_holds(args.holds)
    stored = json.loads((args.stored / "place" / "placement.json").read_text(encoding="utf-8"))
    M_mark = np.array(stored["model_to_world"])
    points, normals = scan_world(args.stored, M_mark)
    thin_p, thin_n = planes.thin(points, normals, CLOUD_CELL)
    rigid, sized, _ = starts(doc, points, normals, cameras(args.stored / "poses.json"), thin_p, thin_n)
    dense = points[np.random.default_rng(1).permutation(len(points))[:RELIEF_POINTS]]
    fits, calibration = variants(doc, holds, hold_fit.Scan(dense, thin_p, thin_n), rigid, sized, M_mark, points)
    corners = corners_placed(doc, M_mark, stored["numbers"].get("disagreeing_sheets", []))
    placements = {"sized ICP": sized, **{k: M for k, (M, _) in fits.items() if M is not None}}
    rows = {k: compare(doc, corners, M, M_mark) for k, M in placements.items()}
    result = {"rows": rows, "fits": {k: n for k, (_, n) in fits.items()}, "calibration": calibration,
              "placements": {k: v.tolist() for k, v in placements.items()}}
    (args.result / "variants.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (args.result / "table.md").write_text(table(rows), encoding="utf-8")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="placement-variants", description=__doc__.splitlines()[0])
    for name in ("--stored", "--model", "--holds", "--result"):
        p.add_argument(name, type=Path, required=True)
    result = run(p.parse_args(argv))
    print(table(result["rows"]))
    for name, n in result["fits"].items():
        print(name, "placed" if n["placed"] else "refused: " + "; ".join(n["reasons"]), "| left out",
              n.get("left_out_in_plane_mm_p50_p90_max"), "| matched", n.get("holds_matched"), "| scale", n.get("scale"))
    print(json.dumps(result["calibration"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
