import json

import cv2
import numpy as np
import pytest

from scanpipe.holds import filters, heightmap
from scanpipe.holds.detection import Detection
from scanpipe.holds.evidence import measure
from scanpipe.holds.locate import check_camera, lift
from scanpipe.holds.outlines import add_outlines, label_holds
from scanpipe.holds.refine import facet_of, main, refine, usable

CELL = 2.0
RULES = filters.Rules()


def wall(holds=(), gaps=(), foreign=()):
    """A flat 800 x 800 mm wall with round 30 mm high holds (a, b, radius), unseen and far-off squares."""
    h = np.zeros((400, 400), np.float32)
    yy, xx = np.mgrid[0:400, 0:400]
    a, b = (xx + 0.5) * CELL, 800 - (yy + 0.5) * CELL
    for ca, cb, r in holds:
        h[np.hypot(a - ca, b - cb) <= r] = 30
    for value, squares in ((np.nan, gaps), (380.0, foreign)):
        for ca, cb, half in squares:
            h[(abs(a - ca) <= half) & (abs(b - cb) <= half)] = value
    return heightmap.from_heights(h, 0.0, 800.0, CELL)


def det(a, b, half, conf=0.8, **kw):
    return Detection(id=f"{a}-{b}", a=a, b=b, half=half, conf=conf, **kw)


def test_decode_marks_no_data():
    h = heightmap.decode(np.array([[0, 500, 800]], np.uint16))
    assert np.isnan(h[0, 0]) and h[0, 1] == 0 and h[0, 2] == 30


def test_block_median_is_nan_only_without_any_data():
    g = np.full((4, 8), np.nan, np.float32)
    g[0, 0] = 5
    out = heightmap.block_median(g, 4)
    assert out[0, 0] == 5 and np.isnan(out[0, 1])


def test_a_wall_without_any_surface_has_no_relief():
    hm = heightmap.from_heights(np.full((50, 50), np.nan, np.float32), 0, 100, CELL)
    assert np.isnan(hm.relief).all()


def test_relief_shows_holds_and_not_the_wall():
    hm = wall([(400, 400, 40)])
    assert hm.relief[200, 200] == pytest.approx(30, abs=2)
    assert hm.relief[50, 50] == pytest.approx(0, abs=1)


def test_evidence_of_a_hold_a_flat_mark_and_a_gap():
    hm = wall([(400, 400, 40)], gaps=[(200, 200, 60)], foreign=[(600, 600, 60)])
    hold, mark = measure(hm, det(400, 400, 40)), measure(hm, det(400, 150, 30))
    assert hold.rise > 25 and hold.missing < 0.1
    assert mark.rise == pytest.approx(0, abs=1)
    assert measure(hm, det(200, 200, 30)).missing > 0.9
    assert measure(hm, det(600, 600, 30)).foreign > 0.9


def test_a_detection_outside_the_facet_is_all_missing():
    assert measure(wall(), det(-500, 400, 30)).missing == 1


def test_filters_keep_the_hold_and_drop_mark_gap_and_far_off_surface():
    hm = wall([(400, 400, 40)], gaps=[(200, 200, 60)], foreign=[(600, 600, 60)])
    kept = filters.apply(hm, [det(400, 400, 45), det(400, 150, 30), det(200, 200, 30), det(600, 600, 30)], RULES)
    assert [(d.a, d.b) for d in kept] == [(400, 400)]


def test_a_sure_detection_survives_a_partly_missing_surface():
    hm = wall([(400, 400, 60)], gaps=[(435, 400, 25)])
    unsure, sure = det(400, 400, 50, conf=0.5), det(400, 400, 50, conf=0.95)
    for d in (unsure, sure):
        d.evidence = measure(hm, d)
    assert 0.25 < sure.evidence.missing < 0.6
    assert filters.on_wall(sure, RULES) and not filters.on_wall(unsure, RULES)


def test_a_lone_screw_grows_to_its_hold_once():
    hm = wall([(400, 400, 40)])
    kept = filters.apply(hm, [det(395, 400, 6), det(410, 402, 6, conf=0.6)], RULES)
    assert len(kept) == 1 and kept[0].grown
    assert kept[0].half == pytest.approx(40, abs=4) and abs(kept[0].a - 400) < 4


def test_a_screw_inside_a_detected_hold_goes():
    hm = wall([(400, 400, 40)])
    kept = filters.apply(hm, [det(400, 400, 45), det(395, 400, 6, conf=0.99)], RULES)
    assert len(kept) == 1 and kept[0].half == 45


def test_merge_joins_panels_but_not_detections_of_one_panel():
    near = [det(400, 400, 40, conf=0.9, panel="l"), det(420, 400, 40, panel="r")]
    assert [d.panel for d in filters.merge(near, RULES)] == ["l"]
    same = [det(400, 400, 40, panel="l"), det(420, 400, 40, panel="l")]
    assert len(filters.merge(same, RULES)) == 2


def camera(ca, cb, depth):
    """A camera looking straight at the wall from (ca, cb), depth mm in front; image y down is -b, +z into the wall."""
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    t = -R @ np.array([ca, cb, depth], float)
    return {"R": R.ravel().tolist(), "t": t.tolist(), "params": [1000, 500, 500, 0, 0], "width": 1000, "height": 1000}


FACET = {"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0]}


def test_lift_undoes_the_parallax_of_a_raised_hold():
    hm = wall([(400, 400, 60)])
    found = []
    for ca in (-100, 900):
        cam = camera(ca, 400, 1000)
        x = 0.5 + (400 - ca) / (1000 - 30)  # the hold's centre, 30 mm above the wall
        flat_a = ca + (x - 0.5) * 1000
        assert abs(flat_a - 400) > 10
        found.append(lift(hm, det(flat_a, 400, 60, x=x, y=0.5), cam, FACET))
    for d in found:
        assert d.a == pytest.approx(400, abs=3) and d.b == pytest.approx(400, abs=3)
        assert d.half < 60


def test_lift_leaves_a_ray_past_the_surface_alone():
    d = det(5000, 400, 40, x=0.99, y=0.5)
    assert lift(wall(), d, camera(4000, 400, 1000), FACET) is d


def test_outline_follows_the_hold_and_touching_holds_stay_apart():
    hm = wall([(360, 400, 40), (440, 400, 40)])
    kept = add_outlines(hm, [det(360, 400, 45), det(440, 400, 45)], 150)
    areas = [cv2.contourArea(np.array(d.outline, np.float32)) for d in kept]
    assert len(kept) == 2
    for area in areas:
        assert area == pytest.approx(np.pi * 40 ** 2, rel=0.25)


def test_a_detection_without_enough_relief_gets_no_outline_and_goes():
    hm = wall([(400, 400, 40)])
    assert add_outlines(hm, [det(150, 150, 30)], 150) == []
    assert (label_holds(hm, [det(150, 150, 30)]) <= 1).all()


def test_colour_moves_the_outline_to_the_painted_hold():
    hm = wall([(400, 400, 40)])
    image = np.full((400, 400, 3), (140, 180, 210), np.uint8)
    cv2.circle(image, (202, 200), 20, (30, 30, 200), -1)
    plain = add_outlines(hm, [det(400, 400, 45)], 150)[0].outline
    colour = add_outlines(hm, [det(400, 400, 45)], 150, image)[0].outline
    assert np.mean(colour, axis=0)[0] > np.mean(plain, axis=0)[0] + 1


def test_refine_merges_two_panels_and_outlines():
    hm = wall([(400, 400, 60)])
    cams, dets = {}, []
    for name, ca in (("l", -100), ("r", 900)):
        cams[name] = camera(ca, 400, 1000)
        x = 0.5 + (400 - ca) / 970
        dets.append(det(ca + (x - 0.5) * 1000, 400, 60, panel=name, x=x, y=0.5))
    holds = refine(hm, dets, cams, FACET)
    assert len(holds) == 1 and len(holds[0].outline) >= 6


def test_the_command_reads_and_writes_files(tmp_path):
    raw = np.full((1600, 1600), 500, np.uint16)
    yy, xx = np.mgrid[0:1600, 0:1600]
    raw[np.hypot(xx - 800, yy - 800) <= 80] = 800
    (tmp_path / "ortho").mkdir()
    cv2.imwrite(str(tmp_path / "ortho" / "height-0.png"), raw)
    facet = {"id": "0", **FACET, "extentMm": {"aMin": 0, "aMax": 800, "bMin": 0, "bMax": 800}}
    model = {"Json": json.dumps({"segments": [{"facets": [facet]}]})}
    (tmp_path / "model.json").write_text(json.dumps(model))
    boxes = [{"id": "h", "a": 400, "b": 400, "half": 42, "conf": 0.9}, {"id": "m", "a": 150, "b": 150, "half": 30, "conf": 0.9}]
    (tmp_path / "d.json").write_text(json.dumps(boxes))
    main([str(tmp_path), str(tmp_path / "model.json"), str(tmp_path / "d.json"), "--facet", "0", "--out", str(tmp_path / "o.json")])
    holds = json.loads((tmp_path / "o.json").read_text())["holds"]
    assert [h["id"] for h in holds] == ["h"] and holds[0]["outlineMm"]


def test_a_camera_in_metres_or_without_a_pose_is_refused_clearly():
    metres = camera(4000, 400, 1000)
    metres["t"] = [v / 1000 for v in metres["t"]]
    with pytest.raises(ValueError, match="metres"):
        check_camera(metres, FACET)
    with pytest.raises(ValueError, match="lacks"):
        check_camera({"R": [1] * 9}, FACET)
    with pytest.raises(ValueError, match="R \\(9 numbers\\)"):
        check_camera({**camera(0, 0, 1000), "R": [1, 0, 0]}, FACET)
    check_camera(camera(0, 0, 1000), FACET)


def test_a_perspective_detection_without_x_y_is_skipped_with_a_warning(capsys):
    dets = [det(400, 400, 40, panel="l"), det(400, 400, 40, panel="l", x=0.5, y=0.5), det(400, 400, 40, panel="ortho")]
    kept = usable(dets, {"l": camera(0, 0, 1000)})
    assert len(kept) == 2 and "no x/y" in capsys.readouterr().err


def test_an_unknown_facet_is_named_in_the_error(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"segments": [{"facets": [{"id": "0"}, {"id": "5a"}]}]}))
    with pytest.raises(SystemExit, match="no facet '9'.*0, 5a"):
        facet_of(tmp_path / "m.json", "9")


def test_nan_relief_does_not_leak_into_the_bump_filter():
    hm = wall([(400, 400, 40)], gaps=[(400, 400, 20)])
    assert np.isfinite(heightmap.smooth_relief(hm)).all()
    assert filters.bump_labels(hm, RULES).max() >= 1


def test_a_box_with_too_little_surface_to_measure_a_rise_does_not_pass():
    hm = wall(gaps=[(400, 400, 100)])
    d = det(400, 400, 40, conf=0.99)
    d.evidence = measure(hm, d)
    assert d.evidence.rise is None and not filters.raised(d, RULES)


def test_a_facet_under_five_cells_has_no_relief_instead_of_a_crash():
    hm = heightmap.from_heights(np.full((3, 40), 10.0, np.float32), 0.0, 100.0, CELL)
    assert np.isnan(hm.relief).all()


def test_a_screw_inside_a_hold_seen_in_another_panel_does_not_grow():
    hm = wall([(400, 400, 40)])
    kept = filters.apply(hm, [det(400, 400, 45, panel="r"), det(395, 400, 6, conf=0.99, panel="l")], RULES)
    assert [d.panel for d in kept] == ["r"] and not kept[0].grown
