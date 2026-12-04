"""4x4 similarities: model metres to scan world."""

import numpy as np

MAX_SCALE_CHANGE = 0.02


def parts(M: np.ndarray):
    """(scale, rotation, translation)."""
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    return s, M[:3, :3] / s, M[:3, 3]


def apply(M: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ M[:3, :3].T + M[:3, 3]


def inverse(M: np.ndarray) -> np.ndarray:
    return np.linalg.inv(M)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def scale_check(s: float):
    return abs(s - 1) <= MAX_SCALE_CHANGE, f"size differs by {abs(s - 1):.1%} (limit {MAX_SCALE_CHANGE:.0%})"
