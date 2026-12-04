"""Stage 4: height-aware orthophoto per wall facet (default 0.5 mm per output px).

Facets come from the wall model, placed on the dense surface by ICP (facet_fit). Per facet:
pass 1 (ortho_labels) picks the views per 16 mm cell and the exposure gains, pass 2
(ortho_render) renders and blends. The main facet is also rendered on the flat plane (no height,
the scan-1 method) with the same views, to measure seams before/after.
Writes ortho/facet-<id>.jpg, a 5 mm/px unrolled overview, effective-resolution maps and stats.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facet_fit, facets as facet_model
from .ortho_labels import CELL, fill_empty_cells, gains, label, make_grid
from .ortho_render import render
from .ortho_views import ImageCache, open_scene

THRESHOLDS = (5, 8, 10, 12, 15)


def facet_stats(f, topv, tops, g, seams) -> dict:
    eff = tops[..., 0] * 10  # px per cm
    seen = topv[..., 0] >= 0
    cell_m2 = (CELL * g) ** 2
    e = eff[seen]
    out = {"facet": f.fid, "name": f.name, "area_m2": round(f.area(), 2),
           "covered_m2": round(float(seen.sum() * cell_m2), 2),
           "eff_px_per_cm_p10_p50_p90": np.percentile(e, [10, 50, 90]).round(1).tolist() if len(e) else []}
    for t in THRESHOLDS:
        out[f"share_ge_{t}"] = round(float((e >= t).mean()), 3) if len(e) else 0.0
    out["seams"] = seam_summary(seams)
    return out


def seam_summary(seams) -> dict:
    if not seams:
        return {"count": 0}
    s = np.array([r[0] for r in seams])
    hold = np.array([r[1] for r in seams])
    out = {"count": int(len(s)), "shift_mm_p50_p90": np.percentile(s, [50, 90]).round(2).tolist()}
    for name, m in (("hold", hold), ("plywood", ~hold)):
        if m.any():
            out[name] = {"count": int(m.sum()), "shift_mm_p50_p90": np.percentile(s[m], [50, 90]).round(2).tolist(),
                         "share_gt_2mm": round(float((s[m] > 2).mean()), 3)}
    return out


def render_facet(f, views, depth, cache, small, scene, g, out: Path, flat=False, tag=""):
    grid = make_grid(f, g, scene, flat=flat)
    depth.extra = 0.30 if flat else 0.0
    topv, tops, samples = label(views, depth, grid)
    if not flat:
        topv = fill_empty_cells(topv)
    gain = gains(views, depth, grid, topv, samples, small)
    canvas = np.zeros((grid.h, grid.w, 3), np.uint8)
    heights = None if flat else np.zeros((grid.h, grid.w), np.uint16)
    seams, used, counts = render(grid, views, depth, cache, topv, gain, canvas, heights)
    cv2.imwrite(str(out / f"facet-{f.fid}{tag}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if heights is not None:
        cv2.imwrite(str(out / f"height-{f.fid}.png"), heights)
    eff = np.clip(tops[..., 0] * 10 / 20 * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out / f"effres-{f.fid}{tag}.png"), cv2.applyColorMap(eff, cv2.COLORMAP_VIRIDIS))
    stats = facet_stats(f, topv, tops, g, seams)
    stats["views_used"] = len(used)
    if heights is not None and (heights > 0).any():
        mm = heights[heights > 0].astype(np.float32) / 10 - 50
        stats["height_mm_p50_p99"] = np.percentile(mm, [50, 99]).round(1).tolist()
    stats["unseen_fallback_share"] = round(counts["fallback_px"] / max(counts["rendered_px"], 1), 4)
    stats["inpainted_share"] = round(counts["inpainted_px"] / max(counts["inpainted_px"] + counts["rendered_px"], 1), 4)
    gv = np.array(list(gain.values())) if gain else np.ones(1)
    stats["gain_ev_p50_p90"] = np.percentile(np.abs(np.log2(gv)), [50, 90]).round(3).tolist()
    return stats, canvas


def shrink(canvas: np.ndarray, g: float, mm_per_px: float = 5.0) -> np.ndarray:
    k = mm_per_px / (g * 1000)
    return cv2.resize(canvas, (max(int(canvas.shape[1] / k), 1), max(int(canvas.shape[0] / k), 1)),
                      interpolation=cv2.INTER_AREA)


def overview(small: list[np.ndarray]) -> np.ndarray:
    h = max(s.shape[0] for s in small)
    row = [np.pad(s, ((h - s.shape[0], 0), (0, 10), (0, 0)), constant_values=255) for s in small]
    return np.concatenate(row, 1)


def place_facets(package, out: Path, wall_model: Path, mesh, placement: Path | None = None) -> tuple[list, dict]:
    """The model's facets in the scan world. A model found in this scan, or placed by `place`, comes with its exact
    placement (`placement`, size included); fitting would move it. Without one the model is fitted to the mesh."""
    model = facet_model.load_facets(wall_model)
    if placement:
        doc = json.loads(placement.read_text(encoding="utf-8"))
        M, stats = np.array(doc["model_to_world"]), {"placement": doc.get("method", "found in this scan")}
    else:
        M, stats = facet_fit.fit(model, mesh, package.manifest, np.load(out / "keyframe-poses.npz")["c2w"])
    with open(out / "ortho" / "facets-world.json", "w", encoding="utf-8") as handle:
        json.dump({"model_to_world": M.tolist(), **stats}, handle, indent=1)
    return facet_model.transform(model, M), stats


def run(package, out: Path, wall_model: Path, g: float = 0.0005, placement: Path | None = None) -> dict:
    d = out / "ortho"
    d.mkdir(exist_ok=True)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    facets, fit_stats = place_facets(package, out, wall_model, mesh, placement)
    views, depth = open_scene(package, out, mesh)
    cache, small = ImageCache(views, 24), ImageCache(views, 2000, reduce=8)
    rows, canvases = [], []
    for f in facets:
        stats, canvas = render_facet(f, views, depth, cache, small, depth.scene, g, d)
        rows.append(stats)
        canvases.append(shrink(canvas, g))  # keep only the overview-scale copy in memory
        del canvas
        print(json.dumps(stats), flush=True)
    cv2.imwrite(str(d / "overview-unrolled.jpg"), overview(canvases), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(d / "height.json", "w", encoding="utf-8") as handle:
        json.dump({"encoding": "u16 = (h_mm + 50) * 10, 0 = none", "scale_mm_per_unit": 0.1, "offset_mm": -50,
                   "no_data": 0, "sign": "h_mm > 0 is out of the wall, along the facet's outward normal u x v",
                   "grid": "same as facet-<id>.jpg: a = aMin + (x + 0.5) g, b = bMax - (y + 0.5) g",
                   "facets": {r["facet"]: {"p50_mm": r.get("height_mm_p50_p99", [None, None])[0],
                                           "p99_mm": r.get("height_mm_p50_p99", [None, None])[1]} for r in rows}}, handle)
    del canvases
    flat, _ = render_facet(facets[0], views, depth, cache, small, depth.scene, g, d, flat=True, tag="-flat")
    return {"mm_per_px": g * 1000, "facet_fit": fit_stats, "facets": rows,
            "main_facet_flat_plane": {k: flat[k] for k in ("eff_px_per_cm_p10_p50_p90", "seams")}}
