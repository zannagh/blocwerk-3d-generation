"""Main wall as a web mesh: glTF 2.0 JSON with the buffer embedded as base64 (web/mesh.gltf.json) and
the texture as a separate JPEG (web/mesh-texture.jpg), because the page host serves neither .glb nor .bin.
Geometry: the dense mesh cropped to the main facet (-5..+40 cm off the plane), decimated (default
500k triangles, ~15 MB). Texture: the facet's height-aware orthophoto with planar UVs.
Coordinates: metres, x along the wall from a0, y up the facet from b0, z out of the wall.
Loads with three.js r128 GLTFLoader.
"""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facets as facet_model


def crop_to_facet(mesh, f, margin=0.02, depth=(-0.05, 0.40)):
    V = np.asarray(mesh.vertices)
    a, b, n = f.to_abn(V)
    keep = (a > f.a0 - margin) & (a < f.a1 + margin) & (b > f.b0 - margin) & (b < f.b1 + margin) & \
           (n > depth[0]) & (n < depth[1])
    m = o3d.geometry.TriangleMesh(mesh)
    m.remove_vertices_by_mask(~keep)
    m.remove_unreferenced_vertices()
    return m


def to_facet_frame(V, f):
    a, b, n = f.to_abn(V)
    return np.stack([a - f.a0, b - f.b0, n], 1).astype(np.float32)


def gltf(pos, uv, idx, texture_name):
    blobs, views, accessors = [], [], []

    def add(arr, target, comp, typ, minmax=False):
        data = arr.tobytes()
        pad = (-len(data)) % 4
        offset = sum(len(b) for b in blobs)
        blobs.append(data + b"\0" * pad)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": len(arr), "type": typ}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    p = add(pos, 34962, 5126, "VEC3", True)
    t = add(uv, 34962, 5126, "VEC2")
    i = add(idx.ravel().astype(np.uint32), 34963, 5125, "SCALAR")
    buf = b"".join(blobs)
    return {
        "asset": {"version": "2.0", "generator": "scan-pipeline"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "main wall"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p, "TEXCOORD_0": t}, "indices": i, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                "roughnessFactor": 1.0}, "doubleSided": True}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"uri": texture_name, "mimeType": "image/jpeg"}],
        "buffers": [{"byteLength": len(buf), "uri": "data:application/octet-stream;base64," + base64.b64encode(buf).decode()}],
        "bufferViews": views, "accessors": accessors,
    }


def run(out: Path, wall_model: Path, triangles: int = 500000, texture_px: int = 3200, max_texture_bytes: int = 1_000_000) -> dict:
    dst = out / "web"
    dst.mkdir(exist_ok=True)
    M = np.array(json.load(open(out / "ortho" / "facets-world.json"))["model_to_world"])
    f = facet_model.transform(facet_model.load_facets(wall_model), M)[0]
    mesh = crop_to_facet(o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply")), f)
    mesh = mesh.simplify_quadric_decimation(triangles)
    mesh.remove_unreferenced_vertices()
    pos = to_facet_frame(np.asarray(mesh.vertices), f)
    uv = np.stack([pos[:, 0] / (f.a1 - f.a0), 1.0 - pos[:, 1] / (f.b1 - f.b0)], 1).astype(np.float32)
    img = cv2.imread(str(out / "ortho" / f"facet-{f.fid}.jpg"))
    k = texture_px / max(img.shape[:2])
    img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    for quality in (85, 80, 75, 70, 65, 60):
        cv2.imwrite(str(dst / "mesh-texture.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if (dst / "mesh-texture.jpg").stat().st_size <= max_texture_bytes:
            break
    doc = gltf(pos, uv, np.asarray(mesh.triangles), "mesh-texture.jpg")
    (dst / "mesh.gltf.json").write_text(json.dumps(doc, separators=(",", ":")))
    return {"triangles": len(mesh.triangles), "vertices": len(pos), "texture_px": list(img.shape[1::-1]),
            "mb": round(sum(p.stat().st_size for p in dst.iterdir()) / 2 ** 20, 2)}
