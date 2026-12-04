import json

import numpy as np
import pytest
import synthetic_wall
from scanpipe import facets as facet_model
from scanpipe.findfacets import document, folds, regions, run, select
from scanpipe.findfacets.surface import Surface


@pytest.fixture(scope="module")
def found(tmp_path_factory):
    points, normals, c2w = synthetic_wall.wall()
    choice = run.find_surfaces(points, normals, c2w)
    d = tmp_path_factory.mktemp("facets")
    doc = run.write(d, choice)
    M = np.array(json.loads((d / "placement.json").read_text())["model_to_world"])
    return d, doc, M, choice


def by_normal(facets, n):
    return next((f for f in facets if f.n @ np.array(n) > np.cos(np.radians(5))), None)


def world_facets(found):
    d, _, M, _ = found
    return facet_model.transform(facet_model.load_facets(d / "model.json"), M)


def polygon(doc, fid):
    return np.array(next(f for s in doc["segments"] for f in s["facets"] if f["id"] == fid)["outlineMm"]) / 1000


def test_finds_exactly_the_climbing_surfaces(found):
    facets = world_facets(found)
    assert len(facets) == 3
    s = np.sqrt(0.5)
    for n in ([0, -s, s], [0, 0, 1], [1, 0, 0]):
        assert by_normal(facets, n) is not None


def test_main_wall_comes_first_and_is_exact(found):
    main = world_facets(found)[0]
    s = np.sqrt(0.5)
    assert main.fid == "0"
    assert np.degrees(np.arccos(main.n @ [0, -s, s])) < 0.2
    assert abs((main.origin - [0, 0.4, 0]) @ main.n) < 0.003
    assert main.a1 - main.a0 == pytest.approx(4.0, abs=0.12)
    assert main.b1 - main.b0 == pytest.approx(3.0, abs=0.15)
    assert found[1]["segments"][0]["measuredAngleDeg"] == pytest.approx(45.0, abs=0.2)


def test_floor_mat_volume_and_room_are_left_out_with_reasons(found):
    reasons = {x["reason"] for x in found[3].left_out} | {why for _, why in found[3].unsure}
    assert "floor or mat" in reasons
    assert "in front of a bigger surface" in reasons
    assert "not joined to the wall" in reasons


def test_side_wall_is_cut_at_the_overhang(found):
    _, doc, _, _ = found
    side = by_normal(world_facets(found), [1, 0, 0])
    poly = polygon(doc, side.fid)
    corners = side.point(poly[:, 0], poly[:, 1])
    main = world_facets(found)[0]
    assert ((corners - main.origin) @ main.n).min() > -0.01  # nothing behind the overhang
    x, y = poly[:, 0], poly[:, 1]
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    assert area < 0.75 * (side.a1 - side.a0) * (side.b1 - side.b0)  # the outline is not just the rectangle


def test_a_surface_that_runs_past_the_fold_is_cut_there():
    rng = np.random.default_rng(0)
    past, _ = synthetic_wall.patch(synthetic_wall.OVERHANG, (0, 4), (-0.12, 3), rng)  # 12 cm below the kickboard's top
    kick, _ = synthetic_wall.patch(synthetic_wall.KICKBOARD, (0, 4), (0, .4), rng)
    surfaces = [Surface.of(p[0], np.cross(f["u"], f["v"]), p)
                for f, p in ((synthetic_wall.OVERHANG, past), (synthetic_wall.KICKBOARD, kick))]
    main, _ = folds.cut([regions.measure(s, s.points) for s in surfaces])
    corners = main.c + main.polygon[:, :1] * main.u + main.polygon[:, 1:] * main.v
    assert main.points[:, 1].min() < 0.33
    assert corners[:, 1].min() == pytest.approx(0.4, abs=0.03)


def test_document_has_the_format_the_app_reads(found):
    _, doc, _, _ = found
    assert (doc["version"], doc["units"], doc["markers"]) == (1, "mm", [])
    world = doc["world"]
    assert (world["frameSource"], world["gravityKnown"], world["referenceFacet"]) == ("features", True, "0")
    for s in doc["segments"]:
        for f in s["facets"]:
            e, poly = f["extentMm"], np.array(f["outlineMm"])
            assert e["aMax"] > e["aMin"] and e["bMax"] > e["bMin"]
            assert poly.min() >= -0.2 and poly[:, 0].max() <= e["aMax"] + 0.2 and poly[:, 1].max() <= e["bMax"] + 0.2
            assert np.allclose(np.cross(f["u"], f["v"]), f["normal"], atol=1e-4)
            assert len(poly) >= 3 and is_convex(poly)


def is_convex(poly):
    d = np.roll(poly, -1, 0) - poly
    cross = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
    return (cross >= -1.0).all() or (cross <= 1.0).all()


def test_placement_is_a_proper_rotation(found):
    R = found[2][:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1)
    assert np.allclose(R[:, 2], [0, 1, 0])


def test_found_wall_turned_in_the_room_gives_the_same_model(found):
    points, normals, c2w = synthetic_wall.wall()
    a = np.radians(70)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    T[:3, 3] = [2, 0.3, -5]
    kept = run.find_surfaces(points @ T[:3, :3].T + T[:3, 3], normals @ T[:3, :3].T, T @ c2w).kept
    M = document.world_frame(kept[0])
    doc = document.build(document.number(kept, M), M)
    assert len(doc["segments"]) == len(found[1]["segments"])
    for s, t in zip(doc["segments"], found[1]["segments"]):
        f, g = s["facets"][0], t["facets"][0]
        assert np.degrees(np.arccos(np.clip(np.dot(f["normal"], g["normal"]), -1, 1))) < 0.5
        assert f["extentMm"]["aMax"] == pytest.approx(g["extentMm"]["aMax"], abs=100)


def test_wall_without_floor_or_side_still_works():
    points, normals, c2w = synthetic_wall.wall(side=False, mat=False, volume=False, room=False, floor=False)
    assert len(run.find_surfaces(points, normals, c2w).kept) == 2


def test_a_scan_of_only_floor_is_refused():
    rng = np.random.default_rng(0)
    floor = {"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, -1]}
    points, normals = synthetic_wall.patch(floor, (0, 4), (-3, 0), rng)
    with pytest.raises(RuntimeError, match="no climbing surface"):
        run.find_surfaces(points, normals, np.array(synthetic_wall.cameras([2, 0, 1], [0, .7, .7], 20, rng)))


def test_clip_keeps_the_wanted_side():
    square = np.array([[0., 0], [2, 0], [2, 2], [0, 2]])
    half = folds.clip(square, np.array([1.0, 0, -1]))  # a >= 1
    assert half[:, 0].min() == 1 and half[:, 0].max() == 2
    assert len(folds.clip(square, np.array([1.0, 0, -5]))) == 0


def test_a_surface_on_both_sides_of_a_fold_is_not_cut():
    grid = np.stack(np.meshgrid(np.arange(-1, 1, .05), np.arange(0, 1, .05)), -1).reshape(-1, 2)
    flat = Surface.of(np.zeros(3), np.array([0., 0, 1]), np.c_[grid, np.zeros(len(grid))])
    rib = Surface.of(np.zeros(3), np.array([1., 0, 0]), np.c_[np.zeros(len(grid)), grid[:, 1], np.abs(grid[:, 0])])
    for s in (flat, rib):
        regions.measure(s, s.points)
    line, note = folds.fold_line(flat, rib)
    assert line is None and "goes on" in note
    assert folds.fold_line(rib, flat)[0] is not None


def test_level_surfaces_give_the_floor_height():
    flat = Surface.of(np.zeros(3), np.array([0., 1, 0]), np.array([[0, .2, 0], [1, .2, 1.]]))
    assert select.floor_level([flat]) == pytest.approx(0.2)
    assert select.floor_level([]) is None


@pytest.mark.parametrize("given_model", [True, False])
def test_panels_rerun_when_the_photo_cameras_change(tmp_path, given_model):
    """The lens refit changes the cameras; panels must notice, with a given wall model and with found facets."""
    from scanpipe import stages
    photo = tmp_path / "IMG_1.jpg"
    photo.write_bytes(b"jpeg")
    ctx = stages.Context(package=None, out=tmp_path, photos=[photo],
                         wall_model=tmp_path / "model.json" if given_model else None)
    (tmp_path / "photos").mkdir()

    def cameras(f):
        doc = {"photos": {"IMG_1": {"camera": {"f": f, "R": [1, 0, 0, 0, 1, 0, 0, 0, 1], "t": [0, 0, 0]}}}}
        (tmp_path / "photos" / "photos.json").write_text(json.dumps(doc), encoding="utf-8")
        return stages.STAGES["panels"].inputs(ctx)
    assert cameras(3000.0) != cameras(3012.5)
    assert stages.STAGES["panels"].applies(ctx)


def test_ortho_uses_the_exact_placement_of_found_facets(found, tmp_path, monkeypatch):
    from scanpipe import facet_fit, ortho
    d, _, M, _ = found
    (tmp_path / "facets").mkdir()
    (tmp_path / "ortho").mkdir()
    for name in ("model.json", "placement.json"):
        (tmp_path / "facets" / name).write_text((d / name).read_text())
    monkeypatch.setattr(facet_fit, "fit", lambda *a: pytest.fail("a found model must not be fitted again"))
    placed, _ = ortho.place_facets(None, tmp_path, tmp_path / "facets" / "model.json", None, tmp_path / "facets" / "placement.json")
    assert np.allclose(placed[0].origin, M[:3, 3], atol=1e-4)


def test_switching_the_model_source_reruns_the_stages_that_use_it(tmp_path):
    from scanpipe import stages
    found = stages.Context(package=None, out=tmp_path)
    given = stages.Context(package=None, out=tmp_path, wall_model=tmp_path / "model.json")
    for name in ("ortho", "panels", "report"):
        fn = stages.STAGES[name]
        assert fn.inputs(found) != fn.inputs(given), name
    assert stages.STAGES["facets"].applies(found) and not stages.STAGES["facets"].applies(given)
