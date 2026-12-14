"""Planar wall facets from the wall's geometry model (model.json from the web app).

Each facet has an origin, in-plane axes u (along) and v (up the facet), a normal u x v pointing
out of the wall, and an extent in mm, in a model world with x right, y into the wall, z up.
`transform` places them in the scan world with a 4x4 (rigid or similarity) model-to-world matrix.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Facet:
    fid: str
    name: str
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray
    a0: float
    a1: float
    b0: float
    b1: float

    def point(self, a, b):
        return self.origin + np.multiply.outer(a, self.u) + np.multiply.outer(b, self.v)

    def to_abn(self, X):
        d = X - self.origin
        return d @ self.u, d @ self.v, d @ self.n

    def area(self) -> float:
        return (self.a1 - self.a0) * (self.b1 - self.b0)


def load_facets(model_json: Path) -> list[Facet]:
    with open(model_json, encoding="utf-8") as handle:
        return facets_of(json.loads(json.load(handle)["Json"]))


def facets_of(model: dict) -> list[Facet]:
    """The facets of a wall model document (the `Json` part of model.json), in model metres."""
    out = []
    for seg in model["segments"]:
        for f in seg["facets"]:
            e = f["extentMm"]
            u, v = np.array(f["u"], float), np.array(f["v"], float)
            n = np.cross(u, v)
            n /= np.linalg.norm(n)
            out.append(Facet(str(f["id"]), seg["name"], np.array(f["origin"]) / 1000.0, u, v, n,
                             e["aMin"] / 1000, e["aMax"] / 1000, e["bMin"] / 1000, e["bMax"] / 1000))
    return out


def transform(facets: list[Facet], M: np.ndarray) -> list[Facet]:
    s = np.cbrt(np.linalg.det(M[:3, :3]))
    R = M[:3, :3] / s
    return [Facet(f.fid, f.name, M[:3, :3] @ f.origin + M[:3, 3], R @ f.u, R @ f.v, R @ f.n,
                  f.a0 * s, f.a1 * s, f.b0 * s, f.b1 * s) for f in facets]


def ray_hits_rect(C, X, facet: Facet, eps: float = 0.02):
    """True where the segment C->X crosses the facet rectangle (strictly between)."""
    d = X - C
    denom = d @ facet.n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = ((facet.origin - C) @ facet.n) / denom
    P = C + s[..., None] * d
    a, b, _ = facet.to_abn(P)
    return (np.abs(denom) > 1e-9) & (s > eps) & (s < 1 - eps) & \
        (a > facet.a0) & (a < facet.a1) & (b > facet.b0) & (b < facet.b1)
