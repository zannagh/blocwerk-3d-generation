"""Hold placement against a stored marker placement, from a scan job's stored result (no pipeline rerun).

    python -m scanpipe.evaluation.stored_compare --stored <result folder> --model <model json> --holds <csv or json>
        --result <new folder>

<result folder> is a scan job's unpacked result: place/placement.json (by markers), cloud/point-cloud.ply (the scan's
cleaned dense cloud in model metres) and poses.json. The cloud goes back into the scan world with the stored
placement; the facets' ICP start (rigid, then with the size free) and the hold placement are then made on it as the
`place` stage would, with the dense cloud in place of the surface mesh. Sheets: where each placement puts the
model's sheet corners against where the marker placement puts them (sheets the marker fit left out stay out); the
marker fit's own left-out numbers are copied from its placement.json. Writes compare.json and table.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .. import facet_fit
from ..facets import facets_of
from ..findfacets import planes
from ..placing import hold_fit, known_holds, marker_fit, start
from ..placing.reference import CLOUD_CELL
from ..placing.refusal import PlacementRefused
from ..placing.similarity import apply, parts
from . import holds_export
from .placement_metrics import compare, corners_placed, table

START_POINTS = 400000
RELIEF_POINTS = 4000000


def parse(argv):
    p = argparse.ArgumentParser(prog="stored-compare", description=__doc__.splitlines()[0])
    for name in ("--stored", "--model", "--holds", "--result"):
        p.add_argument(name, type=Path, required=True)
    return p.parse_args(argv)


def load_holds(path: Path) -> known_holds.KnownHolds:
    if path.suffix.lower() != ".csv":
        return known_holds.load(path)
    import csv
    with open(path, newline="", encoding="utf-8") as handle:
        return known_holds.parse(known_holds.document(holds_export.items(csv.DictReader(handle)), None))


def cameras(poses: Path) -> np.ndarray:
    frames = json.loads(poses.read_text(encoding="utf-8"))["frames"]
    return np.array([np.array(f["pose"], float).reshape(4, 4).T for f in frames if f.get("source") == "sfm"])


def scan_world(stored: Path, M_mark):
    """The stored dense cloud back in the scan world, with its normals."""
    cloud = o3d.io.read_point_cloud(str(stored / "cloud" / "point-cloud.ply"))
    R = parts(M_mark)[1]
    return apply(M_mark, np.asarray(cloud.points)), np.asarray(cloud.normals) @ R.T


def starts(doc, points, normals, c2w, thin_p, thin_n) -> tuple[np.ndarray, np.ndarray, dict]:
    facets = facets_of(doc)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(points), min(START_POINTS, len(points)), replace=False)
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[pick]))
    rigid, numbers = start.rigid_or_refused(facet_fit.fit_cloud, facets, target, {}, c2w)
    sized, checked = start.checked(rigid, numbers, facets, thin_p, thin_n)
    return rigid, sized, checked


def by_holds(doc, holds, scan, start) -> tuple[np.ndarray | None, dict]:
    t = time.time()
    try:
        M, numbers = hold_fit.fit(doc, holds, scan, start)
        return M, {"placed": True, "seconds": round(time.time() - t, 1), **numbers}
    except PlacementRefused as refused:
        return None, {"placed": False, "reasons": refused.reasons, "seconds": round(time.time() - t, 1),
                      **refused.numbers}


def unjudged(doc, holds, scan, start) -> np.ndarray | None:
    """Where the hold fit would put the model if its final judgement were skipped (diagnosis of a refusal only)."""
    judge = hold_fit.decide
    hold_fit.decide = lambda numbers: None
    try:
        return hold_fit.fit(doc, holds, scan, start)[0]
    except PlacementRefused:
        return None
    finally:
        hold_fit.decide = judge


def run(args) -> dict:
    args.result.mkdir(parents=True, exist_ok=False)
    doc = marker_fit.load_document(args.model)
    holds = load_holds(args.holds)
    stored = json.loads((args.stored / "place" / "placement.json").read_text(encoding="utf-8"))
    if stored["method"] != "markers":
        raise SystemExit(f"the stored placement is by {stored['method']}, not by markers")
    M_mark = np.array(stored["model_to_world"])
    points, normals = scan_world(args.stored, M_mark)
    thin_p, thin_n = planes.thin(points, normals, CLOUD_CELL)
    rigid, sized, icp_numbers = starts(doc, points, normals, cameras(args.stored / "poses.json"), thin_p, thin_n)
    dense = points[np.random.default_rng(1).permutation(len(points))[:RELIEF_POINTS]]
    scan = hold_fit.Scan(dense, thin_p, thin_n)
    placements = {"markers (stored)": M_mark, "rigid ICP": rigid, "sized ICP": sized}
    fits = {}
    for name, start in (("holds", sized), ("holds from the unchecked rigid start (size 1.0)", rigid)):
        M, fits[name] = by_holds(doc, holds, scan, start)
        if M is not None:
            placements[name] = M
        elif (M := unjudged(doc, holds, scan, start)) is not None:
            placements[f"{name} (refused; unjudged)"] = M
    corners = corners_placed(doc, M_mark, stored["numbers"].get("disagreeing_sheets", []))
    rows = {name: compare(doc, corners, M, M_mark) for name, M in placements.items()}
    result = {"rows": rows, "hold_fits": fits, "icp": icp_numbers, "marker_fit": stored["numbers"],
              "known_holds": {"count": len(holds), "skipped": holds.skipped},
              "cloud_points": int(len(points)), "placements": {k: v.tolist() for k, v in placements.items()}}
    (args.result / "compare.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (args.result / "table.md").write_text(table(rows), encoding="utf-8")
    return result


def main(argv=None) -> int:
    result = run(parse(argv))
    print(table(result["rows"]))
    for name, fit in result["hold_fits"].items():
        print(name, "placed" if fit["placed"] else "refused: " + "; ".join(fit["reasons"]))
        print(json.dumps({k: v for k, v in fit.items() if k != "reasons"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
