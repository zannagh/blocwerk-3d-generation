import cv2
import numpy as np

from scanpipe import photo_lens
from scanpipe import photo_lens_fit as f
from scanpipe.facets import Facet
from scanpipe.photo_camera import PhotoCamera
from scanpipe.photo_lens_match import match
from scanpipe.photo_lens_view import colour


def camera(k1=-0.002, k2=0.0004):
    return PhotoCamera(np.eye(3), np.zeros(3), 1600.0, 2016.0, 1512.0, k1, k2, 4032, 3024)


def seen(true, assumed, n=1500, noise=0.5, seed=0):
    """Matches of a bumpy wall seen by `true`, to be explained starting from `assumed`."""
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(40, 3990, n), rng.uniform(40, 2980, n)
    d = true.rays(u, v)
    points = d * (rng.uniform(2.0, 4.0, n) / d[:, 2])[:, None]
    return f.Matches(assumed, points, np.stack([u, v], 1) + rng.normal(0, noise, (n, 2)))


def test_a_wrong_lens_is_found_and_accepted():
    truth, wrong = camera(), camera(-0.0116, 0.0042)
    (cam, verdict), = f.refine([seen(truth, wrong)])
    assert verdict["accepted"]
    assert verdict["checked_px_p50_p90_new"][0] < 1.0 < verdict["checked_px_p50_p90_old"][0]
    assert abs(cam.k1 - truth.k1) < 0.003


def test_a_camera_that_is_already_right_is_kept():
    truth = camera()
    s = seen(truth, truth)
    (cam, verdict), = f.refine([s])
    assert not verdict["accepted"] and cam is truth


def test_matches_that_only_fit_the_fitting_blocks_are_rejected():
    s = seen(camera(), camera())
    s.pixels[~s.check_half()] += (6.0, 0.0)  # a shift only the fitting half shows
    (cam, verdict), = f.refine([s])
    assert not verdict["accepted"] and cam is s.cam


def test_too_few_matches_change_nothing():
    s = seen(camera(), camera(-0.01, 0.004), n=20)
    (cam, verdict), = f.refine([s])
    assert cam is s.cam and verdict["why"] == "too few matches"


def test_a_shifted_picture_is_found_where_it_moved():
    rng = np.random.default_rng(2)
    image = cv2.GaussianBlur(rng.integers(0, 255, (400, 500, 3), np.uint8), (0, 0), 2)
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 7], [0, 1, -4]]), (500, 400))
    centres, found = match(image, moved, np.ones((400, 500), bool))
    assert len(centres) > 20
    assert np.abs(np.median(found - centres, axis=0) - (7, -4)).max() < 0.3


def test_a_point_takes_the_colour_of_the_nearest_facet():
    u, v = np.array((1.0, 0, 0)), np.array((0, 1.0, 0))
    wall = Facet("0", "0", np.zeros(3), u, v, np.cross(u, v), 0.0, 1.0, 0.0, 1.0)
    image = np.full((500, 500, 3), 90, np.uint8)
    bgr, owner = colour(np.array([(0.5, 0.5, 0.02), (0.5, 0.5, 2.0)]), [(wall, image)])
    assert owner.tolist() == [0, -1] and bgr[0].tolist() == [90, 90, 90]


def with_faces(s, side):
    """Marks the matches selected by `side` as a second wall face."""
    s.faces = np.where(side, "1", "0")
    return s


def test_a_fit_that_makes_one_wall_face_worse_is_refused():
    truth = camera()
    s = seen(truth, truth, n=540, noise=0.3)
    side = np.zeros(540, bool)
    side[::14] = True  # a few matches on a side face, already right
    s.pixels[~side] += (s.pixels[~side] - (2016, 1512)) * 0.004  # the rest off, growing outwards
    (cam, verdict), = f.refine([with_faces(s, side)])
    assert not verdict["accepted"] and cam is s.cam and "face" in verdict["why"] and "1" in verdict["why"]


def test_one_match_in_the_fitting_half_cannot_carry_a_camera():
    s = seen(camera(), camera(-0.0116, 0.0042), n=400)
    keep = np.nonzero(s.check_half())[0][:79].tolist() + np.nonzero(~s.check_half())[0][:1].tolist()
    s.points, s.pixels = s.points[keep], s.pixels[keep]
    (cam, verdict), = f.refine([s])
    assert cam is s.cam and verdict["why"] == "too few matches"


def test_matches_only_in_the_middle_do_not_judge_a_lens():
    s = seen(camera(), camera(), n=4000)
    middle = (np.abs(s.pixels - (2016, 1512)) < 500).all(1)
    s.points, s.pixels = s.points[middle], s.pixels[middle] + (3.0, 0.0)
    (cam, verdict), = f.refine([s])
    assert cam is s.cam and "cover" in verdict["why"]


def test_a_correction_stuck_at_its_bound_is_refused():
    truth = camera(-0.06, 0.004)
    (cam, verdict), = f.refine([seen(truth, camera())])
    assert not verdict["accepted"] and "bound" in verdict["why"]


def test_two_rounds_cannot_add_up_past_the_bound():
    base = camera()
    s = seen(camera(-0.04, 0.0004), camera(-0.025, 0.0004))
    s.registered = base
    (cam, verdict), = f.refine([s])
    assert cam is s.cam and "bound" in verdict["why"]


def test_the_check_half_is_not_used_to_fit():
    s = seen(camera(), camera(-0.0116, 0.0042))
    s.pixels[s.check_half()] += (25.0, 0.0)  # if the trial saw these it would follow them
    (_, verdict), = f.refine([s])
    assert not verdict["accepted"] and verdict["checked_px_p50_p90_new"][0] > 15


def test_a_rerun_of_the_photos_stage_makes_the_lens_stage_stale(tmp_path):
    import json
    from scanpipe import photo_lens
    path = tmp_path / "photos" / "photos.json"
    path.parent.mkdir()
    entry = {"camera": camera().to_json(), "lens": {}}
    path.write_text(json.dumps({"photos": {"a": entry}}), encoding="utf-8")
    first = (photo_lens.applied(tmp_path), photo_lens.cameras_digest(tmp_path))
    path.write_text(json.dumps({"photos": {"a": {"camera": camera(-0.01).to_json()}}}), encoding="utf-8")
    assert first[0] and not photo_lens.applied(tmp_path) and photo_lens.cameras_digest(tmp_path) != first[1]


def test_the_face_errors_are_those_of_the_cameras_returned(monkeypatch):
    truth, registered = camera(), camera(-0.0116, 0.0042)
    steps = [camera(-0.006, 0.002), truth]
    seen_with = []

    def matches(cam, image, scene, textures):
        seen_with.append(cam)
        s = seen(truth, cam, n=200, noise=0.0)
        owner = np.zeros(200, int)
        owner[:5] = 1  # a face with too few matches
        return s, owner

    def accept(sets):
        return [(steps.pop(0), {"accepted": True})]

    monkeypatch.setattr(photo_lens, "matches_of", matches)
    monkeypatch.setattr(photo_lens, "refine", accept)
    wall = Facet("0", "0", np.zeros(3), np.eye(3)[0], np.eye(3)[1], np.eye(3)[2], 0.0, 1.0, 0.0, 1.0)
    side = Facet("1", "1", np.zeros(3), np.eye(3)[0], np.eye(3)[1], np.eye(3)[2], 0.0, 1.0, 0.0, 1.0)
    cams, _, faces = photo_lens.refine_all([registered], [None], None, [(wall, None), (side, None)])
    assert cams == [truth] and seen_with[-1] is truth and len(seen_with) == 3
    old, new, n = faces[0]["0"]
    assert old > 2 and new < 0.01 and n == 195 and "1" not in faces[0]
