"""Point-to-plane matching with an adjustable size."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REACH = (0.08, 0.04, 0.02, 0.012)
ROUNDS = 12
FACING = 0.6


def pairs(p, n, tree, tn, M, reach):
    """Moved points, their partners' indices and which points have one (near and facing alike)."""
    x = p @ M[:3, :3].T + M[:3, 3]
    m = n @ M[:3, :3].T
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    d, j = tree.query(x, distance_upper_bound=reach)
    ok = np.isfinite(d)
    ok[ok] = np.einsum("ij,ij->i", m[ok], tn[j[ok]]) > FACING
    return x, d, j, ok


def step(x, q, m, w, scale: bool = True) -> np.ndarray:
    """The small similarity that brings x closer to the planes (q, m); a rigid one when not `scale`."""
    o = x.mean(0)
    y = x - o
    J = np.c_[np.cross(y, m), m, np.einsum("ij,ij->i", y, m)][:, :7 if scale else 6]
    r = np.einsum("ij,ij->i", x - q, m)
    A = (J * w[:, None]).T @ J
    g = np.linalg.solve(A + 1e-9 * np.eye(J.shape[1]), -(J * w[:, None]).T @ r)
    g = np.r_[g, 0.0] if not scale else g
    S = np.eye(4)
    S[:3, :3] = Rotation.from_rotvec(g[:3]).as_matrix() * (1 + g[6])
    S[:3, 3] = o + g[3:6] - S[:3, :3] @ o
    return S


def match(p, n, target, target_normals, M: np.ndarray) -> np.ndarray:
    """M refined so that the points p lie on the target surface; M unchanged where too little meets."""
    tree = cKDTree(target)
    for reach in REACH:
        for _ in range(ROUNDS):
            x, d, j, ok = pairs(p, n, tree, target_normals, M, reach)
            if ok.sum() < 100:
                return M
            w = (1 - (d[ok] / reach) ** 2) ** 2
            M = step(x[ok], target[j[ok]], target_normals[j[ok]], w) @ M
    return M
