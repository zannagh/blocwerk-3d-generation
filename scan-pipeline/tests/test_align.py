import numpy as np
import pytest

from scanpipe.align import frame_focal_ratio, interpolate
from scanpipe.sfm import MIN_BIN, focal_bins


class FakePackage:
    def __init__(self, fx):
        self.K = np.zeros((len(fx), 3, 3))
        self.K[:, 0, 0] = fx


def test_focal_bins_one_bin_for_locked_focus():
    fx = 2552 + np.random.default_rng(0).normal(0, 2, 500)
    assert focal_bins(fx).max() == 0


def test_focal_bins_split_autofocus_and_merge_small_bins():
    fx = np.concatenate([np.full(200, 2500.0), np.full(200, 2560.0), np.full(5, 2600.0)])
    bins = focal_bins(fx)
    assert len(np.unique(bins)) == 2
    assert all(np.sum(bins == b) >= MIN_BIN for b in np.unique(bins))
    assert bins[-1] == bins[250]  # the 5 stragglers joined the nearest bin


def test_frame_focal_ratio_uses_nearest_camera():
    cams = [{"arkit_fx": 2500.0, "f": 2510.0}, {"arkit_fx": 2560.0, "f": 2580.0}]
    r = frame_focal_ratio(FakePackage(np.array([2495.0, 2550.0])), cams)
    assert np.allclose(r, [2510 / 2500, 2580 / 2560])


def test_interpolate_blends_by_time_and_keeps_keyframes():
    n = 5
    ark = np.tile(np.eye(4), (n, 1, 1))
    t = np.array([0.0, 0.1, 5.0, 5.1, 5.2])  # a long gap between frames 1 and 2
    frames = np.array([0, 4])
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 1.0
    out = interpolate(frames, poses, ark, 1.0, t)
    assert np.isclose(out[0, 0, 3], 0.0) and np.isclose(out[4, 0, 3], 1.0)
    assert np.isclose(out[1, 0, 3], 0.1 / 5.2)  # by time, not by frame index


def test_interpolate_needs_two_keyframes():
    with pytest.raises(ValueError):
        interpolate(np.array([0]), np.eye(4)[None], np.eye(4)[None], 1.0, np.zeros(1))
