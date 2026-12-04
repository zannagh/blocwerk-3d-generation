"""Stage `facets`: finds the climbing surfaces in surface/mesh.ply; writes facets/model.json (the app's wall model)
and facets/placement.json (model metres to scan world, exact: no fitting needed afterwards)."""

import json
from pathlib import Path

import numpy as np
import open3d as o3d

from . import beyond, document, folds, planes, regions, select
from .surface import Surface

SAMPLES = 600000


def find_surfaces(points: np.ndarray, normals: np.ndarray, c2w: np.ndarray):
    """What select.choose decided, with outlines."""
    p, n = planes.thin(points, normals)
    surfaces = [regions.measure(s, p) for s in planes.merge(p, planes.find(p, n))]
    for s in surfaces:
        s.views = regions.count_views(s, c2w)
    choice = select.choose(surfaces, len(c2w), lambda s: split_main(s, p, c2w))
    folds.cut(choice.kept)
    for s, _ in choice.unsure:
        s.polygon = regions.outline(s.solid)
    return choice


def split_main(main: Surface, p: np.ndarray, c2w: np.ndarray):
    """The main wall without wide parts beyond its holds, and those parts, measured; or None."""
    found = beyond.split(main)
    if found is None:
        return None
    parts = [regions.measure(Surface(main.c, main.n, main.u, main.v, x), p) for x in found]
    for s in parts:
        s.views = regions.count_views(s, c2w)
    return parts[0], parts[1:]


def write(d: Path, choice) -> dict:
    M = document.world_frame(choice.kept[0])
    surfaces = document.number(choice.kept, M)
    doc = document.build(surfaces, M, choice.unsure, choice.left_out)
    (d / "model.json").write_text(json.dumps({"Json": json.dumps(doc)}), encoding="utf-8")
    (d / "placement.json").write_text(json.dumps({"model_to_world": M.tolist()}, indent=1), encoding="utf-8")
    return doc


def run(out: Path) -> dict:
    d = out / "facets"
    d.mkdir(exist_ok=True)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    mesh.compute_triangle_normals()
    o3d.utility.random.seed(0)
    cloud = mesh.sample_points_uniformly(SAMPLES, use_triangle_normal=True)
    c2w = np.load(out / "keyframe-poses.npz")["c2w"]
    doc = write(d, find_surfaces(np.asarray(cloud.points), np.asarray(cloud.normals), c2w))
    scan = doc["quality"]["scan"]
    for line in doc["quality"]["checks"]["warnings"]:
        print(f"[facets] please look: {line}", flush=True)
    return {"facets": [{"id": f["id"], "tilt_deg": f["measuredAngleDeg"], "extent_mm": f["extentMm"],
                        "outline_corners": len(f["outlineMm"])} for s in doc["segments"] for f in s["facets"]],
            "please_look": doc["quality"]["checks"]["warnings"],
            "left_out": [x for x in scan["leftOut"] if x["areaM2"] > 0.3]}
