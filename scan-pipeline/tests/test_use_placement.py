"""Once `place` placed a model, the later stages use that model where `place` put it, with its size."""

import json

import numpy as np
import pytest
from scanpipe import facet_fit, ortho, stages

FACET = {"id": "0", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, 1], "normal": [0, -1, 0],
         "extentMm": {"aMin": 0, "aMax": 4000, "bMin": 0, "bMax": 3000}}


def model(path, name="main wall"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"Json": json.dumps({"segments": [{"index": 0, "name": name, "facets": [FACET]}]})}))
    return path


def placed(out, method, size=1.0):
    M = np.eye(4)
    M[:3, :3] *= size
    M[:3, 3] = [1.0, 2.0, 3.0]
    (out / "place").mkdir(parents=True, exist_ok=True)
    (out / "place" / "placement.json").write_text(json.dumps({"method": method, "model_to_world": M.tolist(),
                                                              "numbers": {}}))
    return M


def made_by_place(ctx):
    """The .done marker the run leaves after `place` with these options."""
    (ctx.out / ".done").mkdir(exist_ok=True)
    (ctx.out / ".done" / "place.json").write_text(json.dumps({"inputs": stages.STAGES["place"].inputs(ctx)}))


def test_a_marker_placement_brings_its_model_with_the_phones_angles(tmp_path):
    given = model(tmp_path / "given.json")
    model(tmp_path / "place" / "model.json", "phone angles")
    placed(tmp_path, "markers")
    ctx = stages.Context(package=None, out=tmp_path, wall_model=given, place_by_markers=True)
    made_by_place(ctx)
    assert ctx.facet_model() == tmp_path / "place" / "model.json"
    assert ctx.placement() == tmp_path / "place" / "placement.json"


def test_a_reference_placement_brings_the_first_scans_model(tmp_path):
    first = tmp_path / "first" / "facets"
    model(first / "model.json")
    out = tmp_path / "later"
    placed(out, "reference scan")
    ctx = stages.Context(package=None, out=out, reference=first)
    made_by_place(ctx)
    assert ctx.facet_model() == first / "model.json" and ctx.placement() == out / "place" / "placement.json"


def test_without_a_placement_nothing_changes(tmp_path):
    given = model(tmp_path / "given.json")
    assert stages.Context(package=None, out=tmp_path, wall_model=given).placement() is None
    found = stages.Context(package=None, out=tmp_path)
    assert found.facet_model() == tmp_path / "facets" / "model.json"
    assert found.placement() == tmp_path / "facets" / "placement.json"


def test_a_new_placement_reruns_the_stages_that_use_it(tmp_path):
    given = model(tmp_path / "given.json")
    model(tmp_path / "place" / "model.json")
    ctx = stages.Context(package=None, out=tmp_path, wall_model=given, place_by_markers=True)
    placed(tmp_path, "markers")
    made_by_place(ctx)
    before = {n: stages.STAGES[n].inputs(ctx) for n in ("ortho", "panels", "report")}
    placed(tmp_path, "markers", size=1.01)
    for name, old in before.items():
        assert stages.STAGES[name].inputs(ctx) != old, name


@pytest.mark.parametrize("size", [1.0, 0.994])
def test_ortho_takes_the_placement_as_it_is_with_its_size(tmp_path, monkeypatch, size):
    path = model(tmp_path / "place" / "model.json")
    M = placed(tmp_path, "markers", size)
    (tmp_path / "ortho").mkdir()
    monkeypatch.setattr(facet_fit, "fit", lambda *a: pytest.fail("a placed model must not be fitted again"))
    facets, stats = ortho.place_facets(None, tmp_path, path, None, tmp_path / "place" / "placement.json")
    assert stats["placement"] == "markers"
    assert facets[0].a1 == pytest.approx(4.0 * size) and np.allclose(facets[0].origin, M[:3, 3])
    written = json.loads((tmp_path / "ortho" / "facets-world.json").read_text())
    assert np.allclose(written["model_to_world"], M)


def test_ortho_gets_the_placement_from_the_stage(tmp_path, monkeypatch):
    given = model(tmp_path / "given.json")
    model(tmp_path / "place" / "model.json")
    placed(tmp_path, "markers", size=1.005)
    ctx = stages.Context(package=None, out=tmp_path, wall_model=given, place_by_markers=True)
    made_by_place(ctx)
    seen = {}
    monkeypatch.setattr(ortho, "run", lambda package, out, wall_model, placement=None: seen.update(
        model=wall_model, placement=placement) or {})
    stages.STAGES["ortho"](ctx)
    assert seen == {"model": tmp_path / "place" / "model.json", "placement": tmp_path / "place" / "placement.json"}


def stale(tmp_path, method, **options):
    """A placement left by an earlier run with other options (that run's place marker), then this run's context."""
    first = tmp_path / "first" / "facets"
    model(first / "model.json")
    given = model(tmp_path / "given.json")
    model(tmp_path / "place" / "model.json")
    placed(tmp_path, method)
    made_by_place(stages.Context(package=None, out=tmp_path, wall_model=given, place_by_markers=True)
                  if method == "markers" else stages.Context(package=None, out=tmp_path, reference=first))
    return stages.Context(package=None, out=tmp_path, **{k: (given if v == "given" else first if v == "first" else v)
                                                         for k, v in options.items()})


@pytest.mark.parametrize("method,options", [
    ("markers", {"wall_model": "given"}),  # --place-by-markers left out: the old marker placement is not used
    ("markers", {}),  # model found in the scan now
    ("reference scan", {}),  # --reference left out: not silently the scan's own frame
    ("markers", {"reference": "first"}),  # other option than the placement was made with
])
def test_a_placement_from_other_options_stops_the_run(tmp_path, method, options):
    ctx = stale(tmp_path, method, **options)
    for name in ("ortho", "panels", "report"):
        with pytest.raises(SystemExit, match="does not belong to this run"):
            stages.STAGES[name].inputs(ctx)


def test_a_placement_whose_poses_changed_since_stops_the_run(tmp_path):
    ctx = stale(tmp_path, "markers", wall_model="given", place_by_markers=True)
    assert ctx.placed() is not None
    (tmp_path / "poses.json").write_text("new poses")
    with pytest.raises(SystemExit, match="does not belong to this run"):
        ctx.facet_model()
