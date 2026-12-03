"""Raw LiDAR depth as a second opinion on what a frame saw, and free-space carving of the mesh.

The mesh can hold sheets that are not there (ghosts of a moving rope, mat edges smeared by Poisson).
They hide the real wall. A LiDAR depth map is coarse but says directly how far a frame could see.
"""

from collections import OrderedDict

import numpy as np
import open3d as o3d

FRAME_GAP = 3  # a depth map at most this many video frames away counts for a frame
GROSS = 0.15  # m: mesh and LiDAR must differ by more than this before LiDAR overrules the mesh


def tolerance(z):
    return 0.04 + 0.02 * z


class LidarDepths:
    """Depth (m) and confidence under image positions of a video frame, from the nearest depth map."""

    def __init__(self, package, capacity: int = 2500):
        self.package = package
        self.frames = package.depth_frame_indices()
        self.entries = package.depth_entries()
        self.width, self.height = package.size
        self.cache = OrderedDict()
        self.capacity = capacity

    def get(self, frame: int):
        if frame in self.cache:
            self.cache.move_to_end(frame)
            return self.cache[frame]
        value = None
        i = int(np.argmin(np.abs(self.frames - frame))) if len(self.frames) else -1
        if i >= 0 and abs(int(self.frames[i]) - frame) <= FRAME_GAP:
            depth, conf = self.package.load_depth(self.entries[i])
            value = depth.astype(np.float16), conf.astype(np.uint8)
        self.cache[frame] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return value

    def sample(self, frame: int, u: np.ndarray, v: np.ndarray):
        """(depth, confidence) at image positions, zeros where there is no depth map or position."""
        got = self.get(frame)
        if got is None:
            return np.zeros(u.shape, np.float32), np.zeros(u.shape, np.uint8)
        depth, conf = got
        s = depth.shape[1] / self.width
        band = (depth.shape[0] - self.height * s) / 2
        x = np.clip(np.nan_to_num(u) * s, 0, depth.shape[1] - 1).astype(int)
        y = np.clip(np.nan_to_num(v) * s + band, 0, depth.shape[0] - 1).astype(int)
        return depth[y, x].astype(np.float32), conf[y, x]


def overrule(mesh_visible, behind, z, depth, conf):
    """The mesh's verdict per point, corrected where LiDAR clearly disagrees. `behind`: how far (m) the
    point lies behind the mesh's first hit (<= 0: in front); `z`: the point's depth along the axis."""
    sees = (conf >= 1) & (depth > 0) & (depth > z - tolerance(z))
    blocked = (conf >= 2) & (depth > 0) & (depth < z - GROSS - 0.02 * z)
    return (mesh_visible | (sees & (behind > GROSS))) & ~blocked


def free_space_votes(points, frames, lidar: LidarDepths, project):
    """Per point: how many frames measured a surface at it, and how many measured clearly past it.
    `project(frame, points)` gives (u, v, z) with u, v outside the image where the point is not seen."""
    at, past = np.zeros(len(points), np.int32), np.zeros(len(points), np.int32)
    for frame in frames:
        u, v, z = project(frame, points)
        inside = np.nonzero((z > 0.2) & (z < 3.5) & (u > 24) & (u < lidar.width - 24) & (v > 24) & (v < lidar.height - 24))[0]
        if not len(inside):
            continue
        depth, conf = lidar.sample(frame, u[inside], v[inside])
        zi, good = z[inside], (conf >= 2) & (depth > 0)
        at[inside] += good & (np.abs(depth - zi) < tolerance(zi))
        past[inside] += good & (depth > zi + GROSS + 0.03 * zi)
    return at, past


def contradicted(at, past, min_past: int = 8, ratio: float = 5.0):
    """Points most frames look straight through."""
    return (past >= min_past) & (past > ratio * at)


def carve(mesh: o3d.geometry.TriangleMesh, frames, lidar: LidarDepths, project, voxel: float = 0.02):
    """Removes vertices whose `voxel` cell the LiDAR looks through. Returns the removed share."""
    verts = np.asarray(mesh.vertices)
    if not len(verts):
        return 0.0
    cells, inverse = np.unique(np.floor(verts / voxel).astype(np.int32), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    n = np.bincount(inverse)
    centres = np.stack([np.bincount(inverse, verts[:, k]) / n for k in range(3)], 1)
    bad = contradicted(*free_space_votes(centres, frames, lidar, project))[inverse]
    mesh.remove_vertices_by_mask(bad)
    return float(bad.mean())
