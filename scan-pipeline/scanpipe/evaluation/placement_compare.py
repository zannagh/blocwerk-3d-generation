"""Hold placement against the marker placement on a real scan, with the numbers of the no-marker placement study.

    python -m scanpipe.evaluation.placement_compare --out <scan out> --package <scan package> --model <model.json>
        --holds <known holds json> --result <new folder>

<scan out> is a pipeline output whose `place` stage placed the model by markers (`--place-by-markers`): it needs
surface/mesh.ply, poses.json, keyframe-poses.npz, place/placement.json and place/marker-detections.pkl. It is only
read; everything goes into <result> (compare.json, table.md), which must not exist yet. Placements compared: the
facets' rigid ICP, ICP with the size free (the holds' start), and holds from that start.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .. import facet_fit
from ..facets import facets_of
from ..findfacets import planes
from ..findfacets.run import sample
from ..package import ScanPackage
from ..placing import hold_fit, known_holds, marker_fit, start
from ..placing.reference import CLOUD_CELL
from ..placing.refusal import PlacementRefused
from ..placing.run import dense_sample
from . import markers as detection
from .placement_metrics import compare, table


def parse(argv):
    p = argparse.ArgumentParser(prog="placement-compare", description=__doc__.splitlines()[0])
    for name in ("--out", "--package", "--model", "--holds", "--result"):
        p.add_argument(name, type=Path, required=True)
    return p.parse_args(argv)


def marker_placement(out: Path) -> tuple[np.ndarray, dict]:
    doc = json.loads((out / "place" / "placement.json").read_text(encoding="utf-8"))
    if doc["method"] != "markers":
        raise SystemExit(f"{out}/place/placement.json was placed by {doc['method']}, not by markers")
    return np.array(doc["model_to_world"]), doc["numbers"]


def scan_corners(out: Path, doc: dict) -> dict:
    with open(out / "place" / "marker-detections.pkl", "rb") as handle:  # read only: detect_all would write a cache
        dets = pickle.load(handle)
    return marker_fit.scan_corners(dets, out / "poses.json", {m["id"] for m in doc["markers"]})[0]


def icp_starts(out: Path, doc: dict, manifest: dict, points, normals) -> tuple[np.ndarray, np.ndarray, dict]:
    facets = facets_of(doc)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    rigid, numbers = start.rigid_or_refused(facet_fit.fit, facets, mesh, manifest,
                                            np.load(out / "keyframe-poses.npz")["c2w"])
    sized, checked = start.checked(rigid, numbers, facets, points, normals)
    return rigid, sized, checked


def by_holds(doc, holds, scan, start) -> tuple[np.ndarray | None, dict]:
    t = time.time()
    try:
        M, numbers = hold_fit.fit(doc, holds, scan, start)
        return M, {"placed": True, "seconds": round(time.time() - t, 1), **numbers}
    except PlacementRefused as refused:
        return None, {"placed": False, "reasons": refused.reasons, "seconds": round(time.time() - t, 1),
                      **refused.numbers}


def run(args) -> dict:
    args.result.mkdir(parents=True, exist_ok=False)
    doc = marker_fit.load_document(args.model)
    holds = known_holds.load(args.holds)
    M_mark, mark_numbers = marker_placement(args.out)
    corners = scan_corners(args.out, doc)
    points, normals = planes.thin(*sample(args.out), CLOUD_CELL)
    rigid, sized, icp_numbers = icp_starts(args.out, doc, ScanPackage.open(args.package).manifest, points, normals)
    scan = hold_fit.Scan(dense_sample(args.out), points, normals)
    M_holds, hold_numbers = by_holds(doc, holds, scan, sized)
    placements = {"markers": M_mark, "rigid ICP": rigid, "sized ICP": sized}
    if M_holds is not None:
        placements["holds"] = M_holds
    rows = {name: compare(doc, corners, M, M_mark) for name, M in placements.items()}
    rows["markers"]["sheets"]["marker_fit_left_out_in_plane_mm_p50_p90_max"] = \
        mark_numbers.get("left_out_in_plane_mm_p50_p90_max")
    result = {"rows": rows, "holds": hold_numbers, "icp": icp_numbers, "marker_fit": mark_numbers,
              "known_holds": {"count": len(holds), "skipped": holds.skipped, "generation": holds.generation},
              "placements": {k: v.tolist() for k, v in placements.items()}}
    (args.result / "compare.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (args.result / "table.md").write_text(table(rows), encoding="utf-8")
    return result


def main(argv=None) -> int:
    result = run(parse(argv))
    print(table(result["rows"]))
    holds = result["holds"]
    print("holds:", "placed" if holds["placed"] else "refused: " + "; ".join(holds["reasons"]))
    print(json.dumps({k: v for k, v in holds.items() if k != "reasons"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
