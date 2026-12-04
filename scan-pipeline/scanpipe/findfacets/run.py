"""Stage `facets`: finds the climbing surfaces in surface/mesh.ply; writes facets/model.json (the app's wall model)
and facets/placement.json (model metres to scan world, exact: no fitting needed afterwards)."""

import json
from pathlib import Path

import numpy as np
import open3d as o3d

from . import document, folds, planes, regions, select

SAMPLES = 600000


def find_surfaces(points: np.ndarray, normals: np.ndarray, c2w: np.ndarray):
    """Kept surfaces (main first, outlines set) and what was left out."""
    p, n = planes.thin(points, normals)
    surfaces = [regions.measure(s, p) for s in planes.merge(p, planes.find(p, n))]
    for s in surfaces:
        s.views = regions.count_views(s, c2w)
    kept, left_out = select.choose(surfaces, len(c2w))
    return folds.cut(kept), left_out


def write(d: Path, surfaces, left_out) -> dict:
    M = document.world_frame(surfaces[0])
    surfaces = document.number(surfaces, M)
    doc = document.build(surfaces, M, left_out)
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
    kept, left_out = find_surfaces(np.asarray(cloud.points), np.asarray(cloud.normals), c2w)
    doc = write(d, kept, left_out)
    return {"facets": [{"id": f["id"], "tilt_deg": f["measuredAngleDeg"], "extent_mm": f["extentMm"],
                        "outline_corners": len(f["outlineMm"])} for s in doc["segments"] for f in s["facets"]],
            "left_out": [x for x in left_out if x["areaM2"] > 0.3]}
