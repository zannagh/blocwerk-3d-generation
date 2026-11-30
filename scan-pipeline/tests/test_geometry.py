import numpy as np
from scipy.spatial.transform import Rotation

from scanpipe.geometry import apply_similarity_to_pose, blend_poses, robust_similarity, similarity_matrix
from scanpipe.keyframes import KeyframeSettings, select
from scanpipe.video import _balanced_sum


def test_robust_similarity_recovers_scale_and_ignores_outliers():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 3))
    R = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
    b = 1.07 * a @ R.T + [0.5, -1.0, 2.0]
    b[:10] += 5.0  # outliers
    s, R2, t, _ = robust_similarity(a, b)
    assert abs(s - 1.07) < 1e-3
    assert np.allclose(R2, R, atol=1e-3)


def test_apply_similarity_keeps_rotations_orthonormal():
    pose = np.eye(4)
    pose[:3, 3] = [1, 2, 3]
    M = similarity_matrix(2.0, Rotation.from_euler("z", 90, degrees=True).as_matrix(), np.array([0, 0, 1.0]))
    out = apply_similarity_to_pose(M, pose[None])[0]
    assert np.allclose(out[:3, :3] @ out[:3, :3].T, np.eye(3))
    assert np.allclose(out[:3, 3], [-4, 2, 7])


def test_blend_poses_midpoint():
    a, b = np.eye(4)[None], np.eye(4)[None].copy()
    b[0, :3, :3] = Rotation.from_euler("y", 40, degrees=True).as_matrix()
    b[0, :3, 3] = [2, 0, 0]
    mid = blend_poses(a, b, np.array([0.5]))[0]
    assert np.allclose(mid[:3, 3], [1, 0, 0])
    assert abs(Rotation.from_matrix(mid[:3, :3]).magnitude() - np.radians(20)) < 1e-6


def test_balanced_sum_is_shallow():
    expr = _balanced_sum([f"eq(n\\,{i})" for i in range(200)])
    depth, worst = 0, 0
    for ch in expr:
        depth += ch == "("
        depth -= ch == ")"
        worst = max(worst, depth)
    assert worst < 20 and expr.count("eq(") == 200


def test_select_prefers_sharp_and_spaces_frames():
    t = np.arange(90) / 30.0
    c2w = np.tile(np.eye(4), (90, 1, 1))
    c2w[:, 0, 3] = np.linspace(0, 0.03, 90)  # barely moving: spacing keeps only the first pick
    ratio = np.ones(90)
    ratio[5] = 2.0
    blur = np.full(90, 1.0)
    picked = select(t, c2w, ratio, blur, KeyframeSettings())
    assert list(picked) == [5]
