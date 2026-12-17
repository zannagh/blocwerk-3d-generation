"""Stage `facets`: finds the climbing surfaces in surface/mesh.ply; writes facets/model.json (the app's wall model)
and facets/placement.json (model metres to scan world, exact: no fitting needed afterwards), facets/cloud.npz (the thinned wall later scans are
matched to) and facets/surfaces.npz. The folder facets/ of the wall's first scan is what --reference takes."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from ..facets import load_facets
from . import beyond, document, edges, folds, kickboard, planes, regions, select
from .surface import Surface

SAMPLES = 600000


def find_surfaces(points: np.ndarray, normals: np.ndarray, c2w: np.ndarray):
    """What select.choose decided, with outlines."""
    p, n = planes.thin(points, normals)
    surfaces = [regions.measure(s, p) for s in planes.merge(p, planes.find(p, n))]
    for s in surfaces:
        s.views = regions.count_views(s, c2w)
    choice = select.choose(surfaces, len(c2w), lambda s: split_main(s, p, c2w))
    rest = without(p, choice.kept)
    select.set_beside(choice, lambda s: regions.measure(replace(s), np.concatenate([s.points, rest])).relief)
    for s in kickboard.mark(choice.kept, select.floor_level(surfaces)):
        kickboard.refit(s, p)
    folds.cut(choice.kept, choice.beside)
    for s, _ in choice.unsure:
        s.polygon = regions.outline(s.solid)
    unsure, level = [s for s, _ in choice.unsure], [s for s in surfaces if s.n[1] > 0.94]
    for s in choice.kept:
        s.edges = edges.classify(s, [o for o in choice.kept if o is not s] + unsure, choice.beside + level, c2w)
    return choice


def without(p: np.ndarray, surfaces) -> np.ndarray:
    """The points that are none of the surfaces' own."""
    on = cKDTree(np.concatenate([s.points for s in surfaces])).query(p, distance_upper_bound=1e-6)[0] < 1e-6
    return p[~on]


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


def sample(out: Path) -> tuple[np.ndarray, np.ndarray]:
    """Points and normals of the scan's surface mesh, the same ones on every call."""
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    mesh.compute_triangle_normals()
    o3d.utility.random.seed(0)
    cloud = mesh.sample_points_uniformly(SAMPLES, use_triangle_normal=True)
    return np.asarray(cloud.points), np.asarray(cloud.normals)


def save_surfaces(path: Path, kept):
    np.savez_compressed(path, count=len(kept), **{f"{k}-{name}": getattr(s, name) for k, s in enumerate(kept)
                                                  for name in ("c", "n", "points", "polygon")})


def load_surfaces(out: Path) -> list[Surface]:
    """The surfaces this scan's `facets` stage kept, in the scan world."""
    z = np.load(out / "facets" / "surfaces.npz")
    found = [Surface.of(z[f"{k}-c"], z[f"{k}-n"], z[f"{k}-points"]) for k in range(int(z["count"]))]
    for k, s in enumerate(found):
        s.polygon = z[f"{k}-polygon"]
    return found


def run(out: Path) -> dict:
    from ..placing.reference import save_cloud  # placing builds on findfacets
    d = out / "facets"
    d.mkdir(exist_ok=True)
    points, normals = sample(out)
    choice = find_surfaces(points, normals, np.load(out / "keyframe-poses.npz")["c2w"])
    doc = write(d, choice)
    M = np.array(json.loads((d / "placement.json").read_text(encoding="utf-8"))["model_to_world"])
    save_cloud(d / "cloud.npz", points, normals, load_facets(d / "model.json"), M)
    save_surfaces(d / "surfaces.npz", choice.kept)
    scan = doc["quality"]["scan"]
    for line in doc["quality"]["checks"]["warnings"]:
        print(f"[facets] please look: {line}", flush=True)
    return {"facets": [{"id": f["id"], "tilt_deg": f["measuredAngleDeg"], "extent_mm": f["extentMm"],
                        "outline_corners": len(f["outlineMm"])} for s in doc["segments"] for f in s["facets"]],
            "please_look": doc["quality"]["checks"]["warnings"],
            "left_out": [x for x in scan["leftOut"] if x["areaM2"] > 0.3]}
