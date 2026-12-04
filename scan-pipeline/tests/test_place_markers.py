"""Placing a marker model by the sheets on the wall: good input is placed, bad input refused."""

import numpy as np
import pytest
from scanpipe.placing import gravity, marker_fit
from scanpipe.placing.refusal import PlacementRefused
from scanpipe.placing.similarity import parts

S45 = np.sqrt(0.5)
FACETS = [{"id": "0", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, -S45, S45], "normal": [0, -S45, -S45]},
          {"id": "1", "origin": [0, 0, 0], "u": [0, 1, 0], "v": [0, 0, 1], "normal": [1, 0, 0]}]


def model(rows=4, cols=6):
    """A 45 degree wall with a grid of 125 mm sheets and a side wall with four; millimetres."""
    markers = []
    for k in range(rows * cols):
        a, b = 300 + (k % cols) * 900, 300 + (k // cols) * 800
        markers.append(sheet(k, "0", FACETS[0], a, b))
    for k in range(4):
        markers.append(sheet(100 + k, "1", FACETS[1], -1800 + k * 400, 400 + (k % 2) * 900))
    return {"world": {"referenceFacet": "0", "up": [0, 0, 1]}, "markers": markers,
            "segments": [{"facets": [f]} for f in FACETS]}


def sheet(i, fid, f, a, b):
    o, u, v = (np.array(f[k], float) for k in ("origin", "u", "v"))
    corners = [o + (a + da) * u + (b + db) * v for da, db in ((0, 125), (125, 125), (125, 0), (0, 0))]
    return {"id": i, "facet": fid, "cornersWorldMm": np.round(corners, 2).tolist()}


ROOM = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # model z up -> scan y up
A37 = np.radians(37)
TURN = np.array([[np.cos(A37), 0, np.sin(A37)], [0, 1, 0], [-np.sin(A37), 0, np.cos(A37)]])
CAMERAS = (TURN @ ROOM @ np.array([[2.5, -3.0, 1.2], [1.0, -2.5, 1.5], [4.0, -3.5, 1.0]]).T).T + [2, .3, -4]


def tipped(deg):
    """A turn about the model's x axis (along the wall): the marker model's up was this far off."""
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def scan(doc, scale=1.004, noise_mm=2.0, seed=0, mirror=False, tip_deg=0.0):
    """Corners as a scan would triangulate them: a turned, moved and slightly scaled copy with noise; metres."""
    rng = np.random.default_rng(seed)
    R = TURN @ ROOM @ tipped(tip_deg)
    if mirror:
        R = R @ np.diag([-1.0, 1, 1])
    out = {}
    for m in doc["markers"]:
        for c, x in enumerate(m["cornersWorldMm"]):
            out[(m["id"], c)] = scale * R @ (np.array(x) / 1000) + [2, .3, -4] + rng.normal(0, noise_mm / 1000, 3)
    return out


def drop(corners, ids):
    return {k: v for k, v in corners.items() if k[0] not in ids}


def test_good_sheets_give_the_placement_with_its_size():
    doc = model()
    M, numbers = marker_fit.fit(doc, scan(doc), CAMERAS)
    assert parts(M)[0] == pytest.approx(1.004, abs=5e-4)
    x = np.array(doc["markers"][7]["cornersWorldMm"][0]) / 1000
    assert np.linalg.norm(M[:3, :3] @ x + M[:3, 3] - scan(doc)[(7, 0)]) < 0.006
    assert numbers["left_out_in_plane_mm_p50_p90_max"][0] < 5


def test_one_id_in_two_places_is_left_out_and_named():
    doc = model()
    corners = scan(doc)
    for c in range(4):
        corners[(9, c)] = corners[(9, c)] + [0.9, 0, 0]
    _, numbers = marker_fit.fit(doc, corners, CAMERAS)
    assert numbers["disagreeing_sheets"] == [9]
    assert numbers["left_out_in_plane_mm_p50_p90_max"][2] < 20  # the moved sheet is not judged


@pytest.mark.parametrize("name,change,reason", [
    ("half of the sheets missing", lambda doc, c: drop(c, range(0, 28, 2)), "sheets seen"),
    ("main wall sheets missing", lambda doc, c: drop(c, range(4, 24)), "of the main wall"),
    ("scaled 3 %", lambda doc, c: scan(doc, scale=1.03), "size differs"),
    ("mirrored", lambda doc, c: scan(doc, mirror=True), "phone's up"),
    ("a third of the sheets moved", lambda doc, c: {k: v + ([0, .3, 0] if k[0] % 3 == 0 else 0)
                                                    for k, v in c.items()}, "disagree"),
    ("noisy", lambda doc, c: scan(doc, noise_mm=12), "miss"),
    ("sheets only in one row", None, "one line"),
])
def test_bad_input_is_refused(name, change, reason):
    doc = model(rows=1) if change is None else model()
    corners = scan(doc) if change is None else change(doc, scan(doc))
    with pytest.raises(PlacementRefused) as refused:
        marker_fit.fit(doc, corners, CAMERAS)
    assert any(reason in r for r in refused.value.reasons), refused.value.reasons


def test_a_model_without_sheets_is_refused():
    with pytest.raises(PlacementRefused, match="no marker sheets"):
        marker_fit.fit({**model(), "markers": []}, {})


def test_the_main_wall_is_the_reference_facet_and_its_plane():
    ids, axes = marker_fit.main_facets(model())
    assert ids == {"0"} and np.allclose(axes[2], FACETS[0]["normal"], atol=1e-6)


def test_a_wall_that_would_face_away_from_the_cameras_is_refused():
    doc = model()
    behind = 2 * scan(doc)[(7, 0)] - CAMERAS  # cameras mirrored to the back of the wall
    with pytest.raises(PlacementRefused, match="face away"):
        marker_fit.fit(doc, scan(doc), behind)


@pytest.mark.parametrize("tip", [-2.0, 0.0, 2.0])
def test_the_angles_come_from_the_phones_up_not_the_markers(tip):
    doc = model()
    doc["segments"] = [{"index": i, "declaredAngleDeg": d, "measuredAngleDeg": d, "facets": [f]}
                       for i, (f, d) in enumerate(zip(FACETS, (45.0, 0.0)))]
    M, _ = marker_fit.fit(doc, scan(doc, tip_deg=tip), CAMERAS)
    placed, changed = gravity.with_phone_up(doc, M)
    main = placed["segments"][0]
    assert main["measuredAngleDeg"] == pytest.approx(45 + tip, abs=0.15)
    assert main["facets"][0]["measuredAngleDeg"] == pytest.approx(45 + tip, abs=0.15)
    assert main["declaredVsMeasuredDeg"] == pytest.approx(tip, abs=0.15)
    assert changed["0"][0] == pytest.approx(45, abs=1e-6) and placed["world"]["gravitySource"] == "device"
    assert placed["segments"][1]["measuredAngleDeg"] == pytest.approx(0, abs=0.15)
    assert doc["segments"][0]["measuredAngleDeg"] == 45.0  # the model itself is left as it was


def test_the_angle_lists_the_server_warns_from_follow_the_phone():
    doc = model()
    doc["segments"] = [{"index": i, "declaredAngleDeg": d, "measuredAngleDeg": d, "facets": [f]}
                       for i, (f, d) in enumerate(zip(FACETS, (45.0, 0.0)))]
    doc["quality"] = {"checks": {"declaredVsMeasuredDeg": {"0": 0.0}, "seg0DeclaredVsMeasuredDeg": 0.0}}
    M, _ = marker_fit.fit(doc, scan(doc, tip_deg=2.0), CAMERAS)
    checks = gravity.with_phone_up(doc, M)[0]["quality"]["checks"]
    assert checks["declaredVsMeasuredDeg"]["0"] == pytest.approx(2, abs=0.15)
    assert checks["seg0DeclaredVsMeasuredDeg"] == pytest.approx(2, abs=0.15)
    assert list(checks["declaredVsMeasuredDeg"]) == ["0"]  # segments not listed before stay unlisted
