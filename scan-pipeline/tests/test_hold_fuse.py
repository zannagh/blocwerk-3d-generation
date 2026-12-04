import json

import cv2
import numpy as np
import pytest

from scanpipe.holds import heightmap, refine
from scanpipe.holds.detection import Detection
from scanpipe.holds.fuse import fuse_outlines

CELL = 2.0


def wall(boxes):
    """An 800 x 800 mm wall with 30 mm high boxes (a, b, half)."""
    yy, xx = np.mgrid[0:400, 0:400]
    a, b, h = (xx + 0.5) * CELL, 800 - (yy + 0.5) * CELL, np.zeros((400, 400), np.float32)
    for ca, cb, half in boxes:
        h[(abs(a - ca) <= half) & (abs(b - cb) <= half)] = 30
    return heightmap.from_heights(h, 0.0, 800.0, CELL)


def square(a, b, half):
    return [[a - half, b - half], [a + half, b - half], [a + half, b + half], [a - half, b + half]]


def det(a, b, half, name="h"):
    return Detection(id=name, a=a, b=b, half=half, conf=1.0)


def area(ring):
    return cv2.contourArea(np.array(ring, np.float32))


def fuse(hm, dets, outlines):
    fuse_outlines(hm, dets, {k: {"outlineMm": o, "sure": s} for k, (o, s) in outlines.items()})


def test_a_good_image_outline_stays():
    d = det(400, 400, 40)
    fuse(wall([(400, 400, 40)]), [d], {"h": (square(400, 400, 40), True)})
    assert area(d.outline) == pytest.approx(6400, rel=0.12)


def test_an_image_outline_that_leaks_is_cut_back():
    d = det(400, 400, 40)
    fuse(wall([(400, 400, 40)]), [d], {"h": (square(400, 400, 110), True)})
    assert area(d.outline) < 2.1 * 6400  # 40 mm hold half: at most 16 mm beyond the 3D shape on each side


def test_the_3d_shape_replaces_a_guess():
    d = det(400, 400, 40)
    fuse(wall([(400, 400, 40)]), [d], {"h": (square(400, 400, 12), False)})
    assert area(d.outline) == pytest.approx(6400, rel=0.2)


def test_the_neighbour_is_left_out():
    ds = [det(360, 400, 38, "l"), det(440, 400, 38, "r")]
    fuse(wall([(360, 400, 36), (440, 400, 36)]), ds, {"l": (square(380, 400, 60), True)})
    assert max(a for a, _ in ds[0].outline) < 415


def test_no_surface_keeps_the_3d_outline():
    d = det(400, 400, 40)
    d.outline = square(400, 400, 30)
    fuse(wall([]), [d], {"h": (square(400, 400, 40), True)})
    assert d.outline == square(400, 400, 30)


def test_without_any_3d_outline_only_a_sure_image_outline_on_the_hold_is_taken():
    for outline, sure, taken in ((square(400, 400, 40), True, True), (square(400, 400, 40), False, False),
                                 (square(600, 400, 40), True, False)):
        d = det(400, 400, 40)
        d.outline = None
        fuse(wall([]), [d], {"h": (outline, sure)})
        assert (d.outline == outline) is taken and (taken or d.outline is None)


@pytest.mark.parametrize("outline", [square(600, 400, 40), square(480, 400, 36)], ids=["beside", "on the neighbour"])
def test_an_outline_in_the_wrong_place_does_not_replace_the_3d_one(outline):
    ds = [det(400, 400, 38, "h"), det(480, 400, 38, "n")]
    ds[0].outline = square(400, 400, 36)
    fuse(wall([(400, 400, 36), (480, 400, 36)]), ds, {"h": (outline, True)})
    assert ds[0].outline == square(400, 400, 36)


def test_a_small_hold_smoothing_removes_keeps_its_outline_instead_of_a_guess():
    d = det(400, 400, 6)
    d.outline = square(400, 400, 6)
    fuse(wall([(400, 400, 5)]), [d], {"h": (square(400, 400, 60), False)})
    assert area(d.outline) < 4 * 144


def test_number_ids_match_and_are_counted():
    d = det(400, 400, 40, 7)
    counts = fuse_outlines(wall([(400, 400, 40)]), [d], {"7": {"outlineMm": square(400, 400, 40)}, "9": {"outlineMm": []}})
    assert counts == {"fused": 1, "kept_3d": 0, "image_only": 0, "unmatched": 1}


def test_a_repeated_id_is_refused():
    with pytest.raises(ValueError, match="several detections"):
        fuse(wall([]), [det(100, 100, 40), det(500, 500, 40)], {"h": (square(100, 100, 40), True)})


def test_a_detection_without_image_outline_is_untouched():
    d = det(400, 400, 40)
    d.outline = square(400, 400, 5)
    fuse(wall([(400, 400, 40)]), [d], {})
    assert d.outline == square(400, 400, 5)


def files(tmp_path):
    (tmp_path / "ortho").mkdir()
    h = np.full((800, 800), 500, np.uint16)
    h[320:480, 320:480] = 800
    cv2.imwrite(str(tmp_path / "ortho" / "height-0.png"), h)
    facet = {"id": "0", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, 1], "extentMm": {"aMin": 0, "bMax": 400}}
    model = {"world": {"up": [0, 0, 1], "gravityKnown": True}, "segments": [{"facets": [facet]}]}
    (tmp_path / "model.json").write_text(json.dumps(model))
    (tmp_path / "dets.json").write_text(json.dumps([{"id": "h", "a": 200, "b": 200, "half": 40, "conf": 0.9}]))
    (tmp_path / "img.json").write_text(json.dumps({"h": {"outlineMm": square(200, 200, 40), "sure": True}}))
    return [str(tmp_path), str(tmp_path / "model.json"), str(tmp_path / "dets.json"), "--facet", "0", "--out", str(tmp_path / "o.json")]


def test_command_writes_fused_outlines_and_patches(tmp_path):
    out = tmp_path / "p.json"
    refine.main([*files(tmp_path), "--image-outlines", str(tmp_path / "img.json"), "--patches", str(out), "--scan-id", "s"])
    doc, holds = json.loads(out.read_text()), json.loads((tmp_path / "o.json").read_text())["holds"]
    assert doc["scanId"] == "s" and doc["frame"]["up"] == [0, 1, 0]
    assert doc["holds"][0]["outlineMm"] == holds[0]["outlineMm"]


def test_patches_need_a_scan_id(tmp_path):
    with pytest.raises(SystemExit):
        refine.main([*files(tmp_path), "--patches", str(tmp_path / "p.json")])


@pytest.mark.parametrize("off", [30, 40, 60])
def test_an_outline_half_off_its_hold_does_not_replace_the_3d_one(off):
    d = det(400, 400, 40)
    d.outline = square(400, 400, 38)
    fuse(wall([(400, 400, 40)]), [d], {"h": (square(400 + off, 400, 40), True)})
    assert d.outline == square(400, 400, 38)


def test_an_outline_covering_only_a_corner_of_the_3d_shape_is_refused():
    d = det(400, 400, 40)
    d.outline = square(400, 400, 38)
    fuse(wall([(400, 400, 40)]), [d], {"h": (square(400, 400, 22), True)})  # centred, under half the shape
    assert d.outline == square(400, 400, 38)


@pytest.mark.parametrize("outline", [square(400, 400, 300), square(400, 400, 60)], ids=["huge", "over the neighbour"])
def test_without_a_3d_outline_an_outline_of_any_size_is_not_taken(outline):
    ds = [det(400, 400, 40, "h"), det(450, 400, 10, "n")]
    ds[0].outline = None
    fuse(wall([]), ds, {"h": (outline, True)})
    assert ds[0].outline is None


def test_a_hold_outside_the_height_map_changes_nothing():
    d = det(5000, 5000, 40)
    d.outline = square(5000, 5000, 38)
    fuse(wall([(400, 400, 40)]), [d], {"h": (square(5000, 5000, 40), True)})
    assert d.outline == square(5000, 5000, 38)


def test_the_same_id_twice_in_the_outlines_is_refused_and_a_null_outline_is_ignored():
    with pytest.raises(ValueError, match="twice"):
        fuse_outlines(wall([]), [det(1, 1, 5, 7)], {7: {"outlineMm": []}, "7": {"outlineMm": []}})
    counts = fuse_outlines(wall([]), [det(100, 100, 40)], {"h": {"outlineMm": None}})
    assert sum(counts.values()) == 0
