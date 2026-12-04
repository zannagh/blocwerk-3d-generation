"""The `place` stage: when it runs, what makes it run again, and that a refusal leaves nothing placed."""

import json

import numpy as np
import pytest
from scanpipe import cli, stages
from scanpipe.placing import run as placing
from scanpipe.placing import stage as place_stage
from scanpipe.placing.refusal import PlacementRefused


def context(tmp_path, **kw):
    return stages.Context(package=None, out=tmp_path, **kw)


def test_place_runs_after_facets_and_places_only_when_asked(tmp_path):
    assert cli.ORDER.index("place") == cli.ORDER.index("facets") + 1
    model = tmp_path / "model.json"
    model.write_text("{}")
    place = stages.STAGES["place"]
    assert place.inputs(context(tmp_path)) is None
    assert place.inputs(context(tmp_path, wall_model=model)) is None
    assert place.inputs(context(tmp_path, wall_model=model, place_by_markers=True))["by"] == "markers"
    assert place.inputs(context(tmp_path, reference=tmp_path))["by"] == "reference scan"


def test_dropping_the_option_removes_the_old_placement(tmp_path):
    (tmp_path / "place").mkdir()
    for name in ("placement.json", "model.json", "marker-detections.pkl"):
        (tmp_path / "place" / name).write_text("{}")
    assert stages.STAGES["place"](context(tmp_path)) == {"placed": False}
    assert placing.load(tmp_path) is None and not any((tmp_path / "place").iterdir())


@pytest.mark.parametrize("changed", ["poses.json", "facets/surfaces.npz"])
def test_new_poses_or_surfaces_rerun_place(tmp_path, changed):
    (tmp_path / "facets").mkdir()
    ctx = context(tmp_path, reference=tmp_path)
    before = stages.STAGES["place"].inputs(ctx)
    (tmp_path / changed).write_bytes(b"new")
    assert stages.STAGES["place"].inputs(ctx) != before


def test_the_first_scans_frame_is_kept_once_a_scan_is_placed_on_it(tmp_path, monkeypatch):
    first, later = tmp_path / "first", tmp_path / "later"
    (first / "facets").mkdir(parents=True)
    later.mkdir()
    monkeypatch.setattr(placing, "by_reference", lambda out, reference, surfaces: {"method": "reference scan"})
    monkeypatch.setattr(place_stage, "load_surfaces", lambda out: [])
    place_stage.place(later, first / "facets", None, False)
    place_stage.place(later, first / "facets", None, False)
    assert place_stage.used_by(first) == [str(later)]
    monkeypatch.setattr(stages.findfacets, "run", lambda out: pytest.fail("the first frame was found again"))
    assert stages.STAGES["facets"](context(first))["kept"] == "frame of later scans"


def test_a_changed_reference_reruns_place(tmp_path):
    (tmp_path / "model.json").write_text("one")
    ctx = context(tmp_path, reference=tmp_path)
    before = stages.STAGES["place"].inputs(ctx)
    (tmp_path / "cloud.npz").write_bytes(b"new cloud")
    assert stages.STAGES["place"].inputs(ctx) != before


def test_a_refusal_removes_an_earlier_placement_and_says_why(tmp_path):
    d = tmp_path / "place"
    d.mkdir()
    for name in ("placement.json", "model.json"):
        (d / name).write_text("{}")

    def fit():
        raise PlacementRefused(["the size differs by 3 %"], {"scale": 1.03})
    with pytest.raises(PlacementRefused):
        placing.finish(d, "markers", fit)
    assert not (d / "placement.json").exists() and not (d / "model.json").exists()
    assert json.loads((d / "refused.json").read_text())["reasons"] == ["the size differs by 3 %"]


def test_the_stage_stops_the_run_with_the_reasons(tmp_path, monkeypatch):
    def refuse(out, wall_model):
        raise PlacementRefused(["only 40 % of the sheets seen"], {})
    monkeypatch.setattr(placing, "by_markers", refuse)
    with pytest.raises(SystemExit, match="refused, nothing placed: only 40 % of the sheets seen"):
        place_stage.place(tmp_path, None, tmp_path / "model.json", True)


def test_a_placement_is_written_with_its_numbers(tmp_path):
    d = tmp_path / "place"
    d.mkdir()
    (d / "refused.json").write_text("{}")
    placing.finish(d, "reference scan", lambda: (np.eye(4), {"scale": 1.0}))
    assert placing.load(tmp_path)[1] == {"placement": "reference scan", "scale": 1.0}
    assert not (d / "refused.json").exists()


@pytest.mark.parametrize("argv", [["pkg", "--out", "o", "--place-by-markers"],
                                  ["pkg", "--out", "o", "--reference", "r", "--wall-model", "m.json"]])
def test_options_that_cannot_work_together_are_refused(argv):
    with pytest.raises(SystemExit):
        cli.parse(argv)
