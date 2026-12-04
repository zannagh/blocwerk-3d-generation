"""What later scans are matched to: the wall model, and a thinned cloud of the wall in model metres."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import facets as facet_model
from ..findfacets.planes import thin
from .similarity import apply, inverse, parts

CLOUD_CELL = 0.012
AROUND, BEHIND, BEFORE = 0.10, 0.05, 0.30  # m around a facet's rectangle that belong to the wall


@dataclass
class Reference:
    facets: list
    points: np.ndarray
    normals: np.ndarray

    @classmethod
    def load(cls, folder: Path) -> "Reference":
        folder = Path(folder)
        cloud = np.load(folder / "cloud.npz")
        return cls(facet_model.load_facets(folder / "model.json"), cloud["points"].astype(float),
                   cloud["normals"].astype(float))


def of_wall(points, facets) -> np.ndarray:
    """Mask of the points on or just in front of any facet."""
    keep = np.zeros(len(points), bool)
    for f in facets:
        a, b, h = f.to_abn(points)
        keep |= ((a > f.a0 - AROUND) & (a < f.a1 + AROUND) & (b > f.b0 - AROUND) & (b < f.b1 + AROUND)
                 & (h > -BEHIND) & (h < BEFORE))
    return keep


def save_cloud(path: Path, points, normals, facets, M):
    """`facets` in model metres; `points` in the scan world; M model to world."""
    s, R, _ = parts(M)
    p, n = thin(points, normals, CLOUD_CELL)
    p, n = apply(inverse(M), p), n @ R
    keep = of_wall(p, facets)
    np.savez_compressed(path, points=p[keep].astype(np.float32), normals=n[keep].astype(np.float32))
