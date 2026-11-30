"""Image pairs to match, chosen from the ARKit poses (good enough to find overlap, not to trust).

Each keyframe's look-at point is the centre ray at the median LiDAR depth of the nearest depth
frame. Two keyframes are a pair when their look-at points are close and their viewing
directions agree, plus a few sequential neighbours. ARKit drift (tens of cm) is far below the
pair radius, so loop closures across passes are found too.
"""

import numpy as np
from scipy.spatial import cKDTree

from .package import ScanPackage


def look_at_points(package: ScanPackage, frames: np.ndarray) -> np.ndarray:
    depth_frames = package.depth_frame_indices()
    entries = package.depth_entries()
    out = np.zeros((len(frames), 3))
    for k, f in enumerate(frames):
        j = int(np.argmin(np.abs(depth_frames - f)))
        depth, conf = package.load_depth(entries[j])
        ok = (conf >= 1) & (depth > 0.1)
        h, w = depth.shape
        centre = ok[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        d = float(np.median(depth[h // 4: 3 * h // 4, w // 4: 3 * w // 4][centre])) if centre.any() else 1.5
        c2w = package.c2w[f]
        out[k] = c2w[:3, 3] - c2w[:3, 2] * d
    return out


def select_pairs(package: ScanPackage, frames: np.ndarray, radius: float = 0.9, max_angle: float = 55.0,
                 neighbours: int = 30, sequential: int = 6) -> list[tuple[int, int]]:
    """Index pairs (into `frames`) to match."""
    look = look_at_points(package, frames)
    fwd = -package.c2w[frames, :3, 2]
    centres = package.c2w[frames, :3, 3]
    tree = cKDTree(look)
    cos_max = np.cos(np.radians(max_angle))
    pairs = set()
    if len(frames) < 2:
        return []
    for i in range(len(frames)):
        for j in range(i + 1, min(i + 1 + sequential, len(frames))):
            pairs.add((i, j))
        dist, idx = tree.query(look[i], k=min(4 * neighbours, len(frames)), distance_upper_bound=radius)
        cands = [j for d, j in zip(dist, idx) if np.isfinite(d) and j != i and fwd[i] @ fwd[j] > cos_max]
        # nearest look-at points first, at a similar distance to the wall
        reach_i = np.linalg.norm(look[i] - centres[i])
        cands.sort(key=lambda j: np.linalg.norm(look[i] - look[j])
                   + 0.3 * abs(np.log(np.linalg.norm(look[j] - centres[j]) / reach_i)))
        for j in cands[:neighbours]:
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)
