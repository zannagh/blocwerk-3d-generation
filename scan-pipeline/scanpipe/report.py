"""Stage 5: stats.json (every stage's numbers and runtimes) and small renders for a review page.

Renders (max 1600 px, JPEG): the unrolled overview, effective-resolution maps, the dense mesh as a
shaded relief map of the main facet, and before/after crops (flat plane vs height-aware) of the
main facet's areas with the most relief.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facets as facet_model, webmesh
from .ortho_labels import make_grid

MAX_PX = 1600


def load_stats(out: Path) -> dict:
    stats = {}
    for p in sorted((out / ".done").glob("*.json")):
        with open(p, encoding="utf-8") as handle:
            stats[p.stem] = json.load(handle)
    return stats


def save_small(img: np.ndarray, path: Path, max_px: int = MAX_PX):
    k = max(img.shape[:2]) / max_px
    if k > 1:
        img = cv2.resize(img, (int(img.shape[1] / k), int(img.shape[0] / k)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def relief_map(mesh, facet, g=0.004) -> tuple[np.ndarray, np.ndarray]:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    grid = make_grid(facet, g, scene)
    ys, xs = np.mgrid[0:grid.h, 0:grid.w].astype(float)
    _, nrm, height = grid.surface(xs, ys)
    light = np.array([-0.4, 0.5, 0.75])
    light = light[0] * facet.u + light[1] * facet.v + light[2] * facet.n
    shade = np.clip(nrm @ (light / np.linalg.norm(light)), 0, 1)
    hue = np.clip(height / 0.15, 0, 1)
    rgb = cv2.applyColorMap((hue * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32)
    return (rgb * (0.35 + 0.65 * shade[..., None])).astype(np.uint8), height


def top_relief_windows(height: np.ndarray, g: float, size_m=0.4, count=3):
    k = int(size_m / g)
    h, w = height.shape
    scores = []
    edge = int(0.15 / g)  # keep away from the facet borders (neighbouring facets, floor)
    for y in range(edge, h - k - edge, k // 2):
        for x in range(edge, w - k - edge, k // 2):
            scores.append((float(np.std(height[y:y + k, x:x + k])), y, x))
    scores.sort(reverse=True)
    picked = []
    for s, y, x in scores:
        if all(abs(y - py) >= k or abs(x - px) >= k for _, py, px in picked):
            picked.append((s, y, x))
        if len(picked) == count:
            break
    return [(y * g, x * g, size_m) for _, y, x in picked]


def before_after(ortho: Path, fid: str, windows, g_ortho: float, renders: Path):
    after = cv2.imread(str(ortho / f"facet-{fid}.jpg"))
    before = cv2.imread(str(ortho / f"facet-{fid}-flat.jpg"))
    if after is None or before is None:
        return
    for i, (ym, xm, size) in enumerate(windows):
        y, x, k = int(ym / g_ortho), int(xm / g_ortho), int(size / g_ortho)
        pair = np.concatenate([before[y:y + k, x:x + k], np.full((k, 16, 3), 255, np.uint8), after[y:y + k, x:x + k]], 1)
        save_small(pair, renders / f"seams-before-after-{i}.jpg")


def run(ctx) -> dict:
    out = ctx.out
    renders = out / "renders"
    renders.mkdir(exist_ok=True)
    ortho = out / "ortho"
    overview = cv2.imread(str(ortho / "overview-unrolled.jpg"))
    if overview is not None:
        save_small(overview, renders / "overview-unrolled.jpg")
    for p in sorted(ortho.glob("effres-*.png")):
        save_small(cv2.imread(str(p)), renders / (p.stem + ".jpg"), 800)
    fit_path = ortho / "facets-world.json"
    if fit_path.exists() and ctx.wall_model:
        M = np.array(json.load(open(fit_path, encoding="utf-8"))["model_to_world"])
        main = facet_model.transform(facet_model.load_facets(ctx.wall_model), M)[0]
        mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
        relief, height = relief_map(mesh, main)
        save_small(relief, renders / "relief-main-facet.jpg")
        stats = load_stats(out)
        g = stats.get("ortho", {}).get("stats", {}).get("mm_per_px", 0.5) / 1000
        before_after(ortho, main.fid, top_relief_windows(height, 0.004), g, renders)
    web = webmesh.run(out, ctx.wall_model, remove_floor=ctx.remove_floor) if fit_path.exists() and ctx.wall_model else None
    stats = load_stats(out)
    doc = {"scanId": ctx.package.scan_id, "stages": stats,
           "runtime_s": {k: v["seconds"] for k, v in stats.items()},
           "hosts": {k: v["host"] for k, v in stats.items()}}
    with open(out / "stats.json", "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=1)
    return {"renders": sorted(p.name for p in renders.iterdir()), "web_mesh": web}
