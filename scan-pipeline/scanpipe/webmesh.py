"""The wall as a web mesh: glTF 2.0 JSON with the buffer embedded as base64 (web/mesh.gltf.json) and one texture
as a separate JPEG (web/mesh-texture.jpg), because the page host serves neither .glb nor .bin.
Geometry: the dense mesh cropped to the wall's facets and decimated as one mesh, then split by facet, so facets
that meet share their border vertices. Texture: each facet's height-aware orthophoto with planar UVs, packed into
one atlas (webmesh_atlas); the side facets' images are matched to the main facet's exposure (webmesh_exposure) and
floor and mats in front of the wall are left out (webmesh_floor). Coordinates: wall-model metres in the main facet's frame (x along from a0, y up
from b0, z out of the wall); a placement that changes the size is taken out. Loads with three.js r128 GLTFLoader.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facets as facet_model, webmesh_atlas, webmesh_exposure, webmesh_gltf
from .webmesh_facets import owners, removed_as_floor
from .webmesh_floor import kickboard

SMALL_PIECE = 100  # side-facet fragments with fewer triangles are dropped
QUALITIES = (85, 80, 75, 70, 65, 60)


def to_frame(V, f, size: float = 1.0):
    """Scan-world points into the main facet's frame, in model metres (`size`: the placement's scale)."""
    a, b, n = f.to_abn(V)
    return (np.stack([a - f.a0, b - f.b0, n], 1) / size).astype(np.float32)


def arrays(mesh):
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def crop(mesh, facets, floor: bool = False):
    """The triangles that belong to any of the facets; with `floor`, floor and mats taken out."""
    V, T = arrays(mesh)
    m = o3d.geometry.TriangleMesh(mesh)
    m.remove_triangles_by_mask(owners(V, T, facets, floor) < 0)
    m.remove_unreferenced_vertices()
    return m


def without_crumbs(mesh, owner):
    """`owner` with small loose pieces of the side facets dropped (-1)."""
    labels, sizes, _ = mesh.cluster_connected_triangles()
    small = np.asarray(sizes)[np.asarray(labels)] < SMALL_PIECE
    return np.where(small & (owner > 0), -1, owner)


def split(mesh, facets, owner, charts, atlas_shape, size: float = 1.0):
    """(positions in the main frame, atlas UVs, triangles): per facet its own vertex copies at the same places."""
    V, T = arrays(mesh)
    pos, uv, idx, used = [], [], [], 0
    for i, (f, chart) in enumerate(zip(facets, charts)):
        tris = T[owner == i]
        if not len(tris):
            continue
        keep, local = np.unique(tris, return_inverse=True)
        a, b, _ = f.to_abn(V[keep])
        pos.append(to_frame(V[keep], facets[0], size))
        uv.append(webmesh_atlas.chart_uv(a, b, f, chart, atlas_shape))
        idx.append(local.reshape(-1, 3) + used)
        used += len(keep)
    return np.concatenate(pos), np.concatenate(uv), np.concatenate(idx)


def placement_size(out: Path) -> float:
    M = np.array(json.load(open(out / "ortho" / "facets-world.json", encoding="utf-8"))["model_to_world"])
    return float(np.cbrt(np.linalg.det(M[:3, :3])))


def textured_facets(out: Path, wall_model: Path):
    """(facets in the scan world, their orthophotos): the main facet first, those without an image left out."""
    M = np.array(json.load(open(out / "ortho" / "facets-world.json", encoding="utf-8"))["model_to_world"])
    pairs = []
    for f in facet_model.transform(facet_model.load_facets(wall_model), M):
        image = cv2.imread(str(out / "ortho" / f"facet-{f.fid}.jpg"))
        if image is not None:
            pairs.append((f, image))
        elif not pairs:
            raise RuntimeError(f"no orthophoto of the main facet {f.fid}")
    return [f for f, _ in pairs], [im for _, im in pairs]


def write_texture(path: Path, atlas, main, max_main_bytes: int) -> int:
    """Writes the atlas at the JPEG quality the main facet alone would get within `max_main_bytes`."""
    for quality in QUALITIES:
        if len(cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]) <= max_main_bytes:
            break
    cv2.imwrite(str(path), atlas, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return quality


def run(out: Path, wall_model: Path, triangles: int = 780000, texture_px: int = 3200,
        max_main_texture_bytes: int = 1_000_000, remove_floor: bool = False) -> dict:
    dst = out / "web"
    dst.mkdir(exist_ok=True)
    facets, images = textured_facets(out, wall_model)
    dense = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    state = "off" if not remove_floor else "on" if kickboard(facets) else "asked for, but no low kickboard"
    removed = removed_as_floor(*arrays(dense), facets) if state == "on" else {}
    print(f"floor filter: {state}" + (f", removed m2 per facet {removed}" if state == "on" else ""))
    mesh = crop(dense, facets, remove_floor)
    mesh = mesh.simplify_quadric_decimation(triangles)
    mesh.remove_unreferenced_vertices()
    owner = without_crumbs(mesh, owners(*arrays(mesh), facets))  # any floor filtering was done on the dense mesh
    images, gains = webmesh_exposure.match(images, facets, *arrays(mesh), owner)
    atlas, charts, others = webmesh_atlas.build(images, texture_px)
    x, y, w, h = charts[0]
    quality = write_texture(dst / "mesh-texture.jpg", atlas, atlas[y:y + h, x:x + w], max_main_texture_bytes)
    pos, uv, idx = split(mesh, facets, owner, charts, atlas.shape, placement_size(out))
    doc = webmesh_gltf.document(pos, uv, idx, "mesh-texture.jpg")
    (dst / "mesh.gltf.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return {"triangles": len(idx), "vertices": len(pos), "texture_px": list(atlas.shape[1::-1]),
            "jpeg_quality": quality, "side_facet_sampling": others,
            "floor_filter": state, "floor_removed_m2": removed,
            "facet_gains_bgr": {f.fid: gains[i].tolist() for i, f in enumerate(facets)},
            "facet_triangles": {f.fid: int((owner == i).sum()) for i, f in enumerate(facets)},
            "mb": round(sum(p.stat().st_size for p in dst.iterdir()) / 2 ** 20, 2)}
