"""Photo cameras, levelling, colour curves and degenerate-match rejection."""

import numpy as np
from scipy.spatial.transform import Rotation

from scanpipe.photo_camera import PhotoCamera
from scanpipe.photos_colour import LUMA, apply_tone, balance_gains, luma_curve
from scanpipe.photos_io import list_photos
from scanpipe.photos_register import refine, spread
from scanpipe.photos_render import level_rotation


def camera(k1=0.02, k2=-0.01) -> PhotoCamera:
    R = Rotation.from_euler("xyz", [5, -20, 3], degrees=True).as_matrix()
    return PhotoCamera(R, np.array([0.1, -0.2, 3.0]), 1600.0, 2016.0, 1512.0, k1, k2, 4032, 3024)


def test_rays_invert_projection():
    cam = camera()
    u, v = np.array([100.0, 2016.0, 3900.0]), np.array([200.0, 1512.0, 2900.0])
    X = cam.centre + 2.5 * cam.rays(u, v)
    pu, pv, z, _ = cam.project(X)
    assert np.allclose(pu, u, atol=1e-3) and np.allclose(pv, v, atol=1e-3) and (z > 0).all()


def test_json_round_trip_and_refine_recovers_pose():
    cam = camera()
    assert np.allclose(PhotoCamera.from_json(cam.to_json()).R, cam.R)
    rng = np.random.default_rng(1)
    u, v = rng.uniform(0, 4032, 400), rng.uniform(0, 3024, 400)
    X = cam.centre + rng.uniform(2, 5, (400, 1)) * cam.rays(u, v)
    start = cam.with_params(cam.params() + np.r_[0.01, -0.01, 0.005, 0.02, 0.01, -0.02, 0.03, 0, 0])
    fit = refine(start, np.c_[u, v], X)
    assert np.allclose(fit.centre, cam.centre, atol=1e-3) and abs(fit.f - cam.f) < 0.5


def test_level_rotation_keeps_axis_and_removes_roll():
    R = Rotation.from_euler("zyx", [25, 30, -8], degrees=True).as_matrix()
    L = level_rotation(R)
    assert np.allclose(L[2], R[2])
    assert abs(L[0, 1]) < 1e-9  # camera x is horizontal (world y up)
    assert L[1, 1] < 0  # camera y (image down) points down in the world
    assert np.allclose(L @ L.T, np.eye(3), atol=1e-9)


def test_luma_curve_and_gains_match_exposure_and_white_balance():
    rng = np.random.default_rng(2)
    src = rng.uniform(20, 160, (5000, 3)).astype(np.float32)
    dst = np.clip(src * 1.3 * np.array([0.9, 1.0, 1.1]), 0, 255)  # brighter and warmer
    curve = luma_curve(src @ LUMA, dst @ LUMA)
    toned = apply_tone(src.reshape(50, 100, 3).round().astype(np.uint8), curve, np.ones(3, np.float32))
    gains = balance_gains(toned.reshape(-1, 3).astype(np.float32), dst)
    out = apply_tone(src.reshape(50, 100, 3).round().astype(np.uint8), curve, gains).reshape(-1, 3).astype(float)
    assert np.abs(out - dst).mean() < 4.0
    assert (np.diff(curve) >= 0).all()
    assert abs(float(gains @ LUMA) - 1) < 1e-6


def test_spread_rejects_piled_up_matches():
    rng = np.random.default_rng(3)
    wide = rng.uniform(0, 1000, (200, 2))
    piled = 500 + rng.normal(0, 2, (200, 2))
    assert spread(wide) > 0.3
    assert spread(piled) < 0.01


def test_list_photos_takes_files_and_folders(tmp_path):
    for name in ("a.HEIC", "b.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in list_photos([tmp_path])] == ["a.HEIC", "b.jpg"]
    assert [p.name for p in list_photos([tmp_path / "b.jpg"])] == ["b.jpg"]


def test_harmonised_keeps_the_reference_photo():
    from scanpipe.photos import harmonised
    img = np.full((4, 4, 3), 100, np.uint8)
    assert harmonised(img, {"reference": True}) is img
    assert harmonised(img, None) is img
    darker = harmonised(img, {"luma_curve": (np.arange(256) * 0.5).tolist(), "gains_bgr": [1, 1, 1]})
    assert abs(int(darker[0, 0, 0]) - 50) <= 1
