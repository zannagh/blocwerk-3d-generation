"""The web mesh cut into small pieces (`.bwm`) in wall-model millimetres, so a phone loads only what it shows."""

import base64
import json
import shutil
import struct
from pathlib import Path

import numpy as np

CUBE = 500.0  # mm
MAX_VERTICES = 65535


def read_web_mesh(web: Path):
    """(positions in the main facet's frame (m), 16-bit UVs, triangles) of web/mesh.gltf.json."""
    doc = json.loads((web / "mesh.gltf.json").read_text(encoding="utf-8"))
    data = base64.b64decode(doc["buffers"][0]["uri"].split(",")[1])
    prim = doc["meshes"][0]["primitives"][0]

    def view(accessor, dtype, width, per_item):
        info = doc["accessors"][accessor]
        offset = doc["bufferViews"][info["bufferView"]]["byteOffset"]
        return np.frombuffer(data, dtype, info["count"] * per_item, offset).reshape(-1, width)

    return (view(prim["attributes"]["POSITION"], np.float32, 3, 3),
            view(prim["attributes"]["TEXCOORD_0"], np.uint16, 2, 2), view(prim["indices"], np.uint32, 3, 1))


def to_model_mm(pos, main) -> np.ndarray:
    """Main-facet frame (m) to wall-model millimetres; `main` is the model's own main facet (m)."""
    return 1000 * (main.origin + np.outer(main.a0 + pos[:, 0], main.u) + np.outer(main.b0 + pos[:, 1], main.v)
                   + np.outer(pos[:, 2], main.n))


def pieces(points, triangles):
    """Triangle index groups: one per cube of the triangle's middle, split while a group has too many vertices."""
    cube = np.floor(points[triangles].mean(1) / CUBE).astype(np.int64)
    _, group = np.unique(cube, axis=0, return_inverse=True)
    order = np.argsort(group.ravel(), kind="stable")
    queue = np.split(order, np.nonzero(np.diff(group.ravel()[order]))[0] + 1)
    while queue:
        sel = queue.pop(0)
        if len(np.unique(triangles[sel])) <= MAX_VERTICES:
            yield sel
            continue
        middle = points[triangles[sel]].mean(1)
        axis = int(np.argmax(np.ptp(middle, axis=0)))
        by = sel[np.argsort(middle[:, axis], kind="stable")]
        queue += [by[:len(by) // 2], by[len(by) // 2:]]


def encode(points, uv, triangles):
    """(bytes of one `.bwm`, min, max) for the triangles' own vertices."""
    keep, index = np.unique(triangles, return_inverse=True)
    p = points[keep]
    low = p.min(0).astype(np.float32)
    size = np.maximum(p.max(0) - low, 0).astype(np.float32)
    size[size == 0] = 1.0
    quantised = np.zeros((len(keep), 4), "<u2")
    quantised[:, :3] = np.clip(np.round((p - low) / size * 65535), 0, 65535)
    head = b"BWM1" + struct.pack("<II3f3f", len(keep), index.size, *low, *size)
    body = quantised.tobytes() + uv[keep].astype("<u2").tobytes() + index.reshape(-1).astype("<u2").tobytes()
    return head + body, [float(v) for v in low], [float(v) for v in low + size]


def write(out: Path, folder: Path, main) -> dict:
    """viewer/mesh/ from web/; returns the `mesh` entry of viewer.json."""
    pos, uv, triangles = read_web_mesh(out / "web")
    points = to_model_mm(pos.astype(np.float64), main)
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("*.bwm"):
        stale.unlink()
    chunks = []
    for i, sel in enumerate(pieces(points, triangles)):
        data, low, high = encode(points, uv, triangles[sel])
        (folder / f"{i}.bwm").write_bytes(data)
        chunks.append({"file": f"mesh/{i}.bwm", "min": low, "max": high})
    shutil.copyfile(out / "web" / "mesh-texture.jpg", folder / "texture.jpg")
    from PIL import Image
    with Image.open(folder / "texture.jpg") as image:
        width, height = image.size
    return {"texture": "mesh/texture.jpg", "textureWidth": width, "textureHeight": height, "chunks": chunks}
