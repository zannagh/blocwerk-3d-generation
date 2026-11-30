"""Small rigid-geometry helpers shared by the stages."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# ARKit camera (x right, y up, looks along -z) <-> OpenCV camera (x right, y down, looks along +z)
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def umeyama(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None, scale: bool = True):
    """Similarity (s, R, t) minimising sum w |s R a + t - b|^2."""
    w = np.ones(len(a)) if w is None else w
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    A, B = a - ma, b - mb
    u, sv, vt = np.linalg.svd((B * w[:, None]).T @ A)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    R = u @ d @ vt
    s = float((sv * np.diag(d)).sum() / (w @ (A ** 2).sum(1))) if scale else 1.0
    return s, R, mb - s * R @ ma


def robust_similarity(a: np.ndarray, b: np.ndarray, scale: bool = True, iters: int = 10):
    """Umeyama with Cauchy reweighting; returns (s, R, t, residuals)."""
    w = np.ones(len(a))
    for _ in range(iters):
        s, R, t = umeyama(a, b, w, scale)
        r = np.linalg.norm(a @ R.T * s + t - b, axis=1)
        c = max(np.median(r) * 1.5, 1e-3)
        w = 1.0 / (1.0 + (r / c) ** 2)
    return s, R, t, r


def similarity_matrix(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    return M


def apply_similarity_to_pose(M: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Transforms camera-to-world poses by a world similarity, keeping rotations orthonormal."""
    s = np.cbrt(np.linalg.det(M[:3, :3]))
    R = M[:3, :3] / s
    out = c2w.copy()
    out[..., :3, :3] = R @ c2w[..., :3, :3]
    out[..., :3, 3] = (c2w[..., :3, 3] @ R.T) * s + M[:3, 3]
    return out


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    rel = np.einsum("...ji,...jk->...ik", Ra, Rb)
    cos = np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos))


def blend_poses(pa: np.ndarray, pb: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per row: (1-w) pa + w pb for translation, slerp for rotation."""
    out = np.tile(np.eye(4), (len(w), 1, 1))
    out[:, :3, 3] = pa[:, :3, 3] * (1 - w)[:, None] + pb[:, :3, 3] * w[:, None]
    ra = Rotation.from_matrix(pa[:, :3, :3])
    rb = Rotation.from_matrix(pb[:, :3, :3])
    delta = (ra.inv() * rb).as_rotvec()
    out[:, :3, :3] = (ra * Rotation.from_rotvec(delta * w[:, None])).as_matrix()
    return out


__all__ = ["FLIP", "umeyama", "robust_similarity", "similarity_matrix", "apply_similarity_to_pose",
           "rotation_angle_deg", "blend_poses", "Slerp"]
