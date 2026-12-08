"""A photo's starting focal length (EXIF, or searched when EXIF is missing or wrong) and the EXIF it keeps."""

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scanpipe.photo_camera import PhotoCamera
from scanpipe.photos_io import FULL_FRAME_DIAGONAL_MM, Photo, load_photo, write_jpeg
from scanpipe import photos_register
from scanpipe.photos_register import pick_start, search_starts, solve_pose

W, H = 4032, 3024


def wide_camera() -> PhotoCamera:
    """An ultra-wide phone lens (about 14 mm equivalent) a little over a metre from a wall."""
    R = Rotation.from_euler("xyz", [4, -8, 1], degrees=True).as_matrix()
    return PhotoCamera(R, np.array([0.05, -0.1, 1.2]), 1600.0, W / 2, H / 2, -0.01, 0.003, W, H)


def matches(cam: PhotoCamera, n=3000, seed=2):
    """Photo pixels and world points as registration finds them: a wall with relief and a side wall, 0.7 px noise
    and a fifth of the matches wrong."""
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, W, n), rng.uniform(0, H, n)
    d = cam.rays(u, v)
    depth = (2.4 + rng.uniform(0, 0.25, n)) / np.maximum(d[:, 2], 0.2)  # wall plane 2.4 m ahead, holds on it
    side = u < W * 0.25  # a side wall that comes towards the camera
    depth[side] *= 0.55 + 0.45 * u[side] / (W * 0.25)
    X = cam.centre + depth[:, None] * d
    uv = np.c_[u, v] + rng.normal(0, 0.7, (n, 2))
    wrong = rng.random(n) < 0.2
    uv[wrong] = rng.uniform(0, (W, H), (wrong.sum(), 2))
    return uv, X


def photo(f35: float) -> Photo:
    return Photo("p", np.broadcast_to(np.zeros(3, np.uint8), (H, W, 3)), f35, {})


def f35_of(f_px: float) -> float:
    return f_px * FULL_FRAME_DIAGONAL_MM / float(np.hypot(W, H))


def test_without_exif_the_focal_length_is_searched():
    cam = wide_camera()
    uv, X = matches(cam)
    found, inliers, source, _ = solve_pose(photo(0.0), uv, X)  # 26 mm alone would put the camera metres back
    assert source == "search"
    assert abs(found.f / cam.f - 1) < 0.02
    assert np.linalg.norm(found.centre - cam.centre) < 0.02
    assert len(inliers) > 0.75 * len(uv)


def test_a_right_exif_focal_length_is_kept():
    cam = wide_camera()
    uv, X = matches(cam)
    found, _, source, _ = solve_pose(photo(f35_of(cam.f)), uv, X)
    assert source == "exif" and abs(found.f / cam.f - 1) < 0.02


def test_a_wrong_exif_focal_length_is_overruled():
    cam = wide_camera()
    uv, X = matches(cam)
    found, _, source, _ = solve_pose(photo(26.0), uv, X)  # a main-lens EXIF for an ultra-wide picture
    assert source == "search"
    assert abs(found.f / cam.f - 1) < 0.02 and np.linalg.norm(found.centre - cam.centre) < 0.02


def test_a_near_tie_goes_to_the_middle_start_not_the_shortest():
    scored = [(12.0, "search", 1000), (13.8, "search", 1005), (15.9, "search", 1010), (18.3, "search", 995),
              (21.0, "search", 700)]
    assert pick_start(scored) == (15.9, "search", [12.0, 13.8, 15.9, 18.3])


def test_a_clear_lead_wins_alone():
    scored = [(12.0, "search", 900), (13.8, "search", 1000), (15.9, "search", 960)]
    assert pick_start(scored) == (13.8, "search", [13.8])


def test_a_few_inliers_apart_is_a_tie_even_below_two_percent():
    scored = [(12.0, "search", 50), (13.8, "search", 52), (15.9, "search", 49), (18.3, "search", 40)]
    assert pick_start(scored) == (13.8, "search", [12.0, 13.8, 15.9])


def test_tied_starts_that_are_not_neighbours_are_all_reported_and_the_longest_run_decides():
    scored = [(12.0, "search", 1000), (13.8, "search", 1000), (15.9, "search", 900), (18.3, "search", 1000),
              (21.0, "search", 500), (24.2, "search", 0)]
    assert pick_start(scored) == (13.8, "search", [12.0, 13.8, 18.3])


def test_a_tie_with_the_exif_start_keeps_the_exif_one():
    scored = [(24.0, "exif", 1000 * 1.1), (12.0, "search", 1110), (24.1, "search", 1000), (27.7, "search", 1000)]
    assert pick_start(scored)[:2] == (24.0, "exif")


def test_a_search_start_needs_about_twelve_percent_over_the_exif_one():
    assert pick_start([(24.0, "exif", 1000 * 1.1), (13.8, "search", 1120)])[1] == "exif"
    assert pick_start([(24.0, "exif", 1000 * 1.1), (13.8, "search", 1125)])[1] == "search"


def test_the_seed_draws_the_search_sample(monkeypatch):
    monkeypatch.setattr(photos_register, "START_F35", (12.0, 13.8, 15.9))  # three starts show it, faster
    uv, X = matches(wide_camera(), n=6000)  # more than the sample, so the seed picks which matches it holds
    first = search_starts(photo(0.0), uv, X, seed=0)
    assert search_starts(photo(0.0), uv, X, seed=0) == first
    assert search_starts(photo(0.0), uv, X, seed=1) != first


def exif_jpeg(path, orientation: int, focal35: int | None):
    image = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8)[None, :, None], (32, 1, 3)))
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0112] = "Apple", "iPhone 16 Pro", orientation
    if focal35:
        exif[0x8769] = {0x920A: 2.22, 0xA405: focal35, 0xA434: "iPhone 16 Pro back camera 2.22mm f/2.2"}
    image.save(path, "JPEG", exif=exif.tobytes(), quality=95)


def test_the_written_photo_keeps_its_lens_and_is_upright(tmp_path):
    exif_jpeg(tmp_path / "in.jpg", 6, 14)  # turned 90 degrees by its tag
    loaded = load_photo(tmp_path / "in.jpg")
    assert loaded.size == (32, 64) and loaded.f35 == 14
    write_jpeg(tmp_path / "out.jpg", loaded)
    again = load_photo(tmp_path / "out.jpg")
    assert again.size == (32, 64) and again.f35 == 14 and again.exposure["focal_mm"] == 2.22
    tags = Image.open(tmp_path / "out.jpg").getexif()
    assert tags[0x0112] == 1 and tags[0x0110] == "iPhone 16 Pro"
    assert tags.get_ifd(0x8769)[0xA434].startswith("iPhone 16 Pro back camera")
    assert np.array_equal(cv2.imread(str(tmp_path / "out.jpg")), cv2.imdecode(
        cv2.imencode(".jpg", loaded.image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR))


def test_a_photo_without_a_lens_tag_is_written_as_before(tmp_path):
    exif_jpeg(tmp_path / "in.jpg", 1, None)
    loaded = load_photo(tmp_path / "in.jpg")
    assert loaded.exif == b""
    write_jpeg(tmp_path / "new.jpg", loaded)
    cv2.imwrite(str(tmp_path / "old.jpg"), loaded.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert (tmp_path / "new.jpg").read_bytes() == (tmp_path / "old.jpg").read_bytes()
