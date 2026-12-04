"""glTF 2.0 JSON with one primitive, one texture and the buffer embedded as base64 (what the web app imports)."""

import base64

import numpy as np


class Buffer:
    def __init__(self):
        self.blobs, self.views, self.accessors = [], [], []

    def add(self, arr, target, comp, typ, **extra) -> int:
        data = arr.tobytes()
        offset = sum(len(b) for b in self.blobs)
        self.blobs.append(data + b"\0" * ((-len(data)) % 4))
        self.views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        self.accessors.append({"bufferView": len(self.views) - 1, "componentType": comp, "count": len(arr),
                               "type": typ, **extra})
        return len(self.accessors) - 1


def document(pos, uv, idx, texture_name) -> dict:
    """UVs are stored as normalised 16-bit pairs: a sixteenth of a pixel on a 4096 px texture, half the bytes."""
    buf = Buffer()
    p = buf.add(pos, 34962, 5126, "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist())
    t = buf.add(np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16), 34962, 5123, "VEC2", normalized=True)
    i = buf.add(idx.ravel().astype(np.uint32), 34963, 5125, "SCALAR")
    data = b"".join(buf.blobs)
    return {
        "asset": {"version": "2.0", "generator": "scan-pipeline"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "wall"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p, "TEXCOORD_0": t}, "indices": i, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                "roughnessFactor": 1.0}, "doubleSided": True}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"uri": texture_name, "mimeType": "image/jpeg"}],
        "buffers": [{"byteLength": len(data),
                     "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}],
        "bufferViews": buf.views, "accessors": buf.accessors,
    }
