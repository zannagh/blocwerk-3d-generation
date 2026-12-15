"""A create job: a scan of a wall without a model. The `facets` stage finds the wall in the scan, `place` takes what
it found as the wall's model, and the result names that model instead of the job's."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

import synthetic_wall
from job_fixture import OUTPUT, scan, server_check
from scanpipe import stages
from scanpipe.findfacets import run as findfacets
from scanpipe.job import format as fmt, result, run
from scanpipe.scanrunner import transfer

REAL = ("facets", "place")  # the stages that run for real; the others stand in


def create_bundle(tmp_path, **changes):
    folder = tmp_path / "bundle"
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"schema": fmt.JOB_FORMAT, "mode": "create", "jobId": "1b0c0000-0000-4000-8000-000000000002",
           "scanId": "6f1e0000-0000-4000-8000-000000000001", "wallId": "a3d2", "requestedBy": "e7b1",
           "photos": [{"file": "photos/p01.heic", "name": "p01", "col": 0, "row": 0}]}
    doc.update(changes)
    (folder / "job.json").write_text(json.dumps({k: v for k, v in doc.items() if v is not ...}), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def one_panel_wall():
    """One overhang panel above a kickboard, with floor and mat in front: points, normals and cameras."""
    return synthetic_wall.wall(side=False, volume=False, room=False)


class Stages:
    """`facets` and `place` as they are; the other stages stand in: the scan's stages leave the synthetic wall's
    cameras, the later ones the files the result takes (without place/: that is `place`'s)."""

    def __init__(self, monkeypatch, wall, fail=None):
        self.ran, self.fail = [], fail or {}
        points, normals, c2w = wall
        monkeypatch.setattr(findfacets, "sample", lambda out: (points, normals))
        self.c2w = c2w
        for name in list(stages.STAGES):
            if name not in REAL:
                monkeypatch.setitem(stages.STAGES, name, self.make(name))
            else:
                monkeypatch.setitem(stages.STAGES, name, self.record(name, stages.STAGES[name]))
        monkeypatch.setattr(run, "check_image", lambda image: "docker")
        monkeypatch.setattr(run, "release_volumes", lambda ctx: None)
        monkeypatch.setattr(run.version, "describe", lambda: "scan-process test")

    def record(self, name, real):
        def fn(ctx):
            self.ran.append(name)
            return real(ctx)
        fn.applies, fn.inputs, fn.intact = real.applies, real.inputs, real.intact
        return fn

    def make(self, name):
        def fn(ctx):
            self.ran.append(name)
            if name in self.fail:
                raise self.fail.pop(name)
            if name == "poses":
                np.savez(ctx.out / "keyframe-poses.npz", c2w=self.c2w)
            if name == "viewer":
                for file, content in OUTPUT.items():
                    if not file.startswith("place/") and file != "keyframe-poses.npz":
                        (ctx.out / file).parent.mkdir(parents=True, exist_ok=True)
                        (ctx.out / file).write_text(content, encoding="utf-8")
            return {}
        fn.applies, fn.intact = (lambda ctx: True), (lambda ctx: True)
        fn.inputs = stages.model_input if name in ("ortho", "report") else (lambda ctx: None)
        return fn


def go(tmp_path, **changes):
    return run.run(create_bundle(tmp_path, **changes), scan(tmp_path), tmp_path / "work", "colmap/colmap:test")


def test_reads_a_create_job_without_a_model(tmp_path):
    job = fmt.read_job(create_bundle(tmp_path) / "job.json")
    assert job.create and job.mode == "create"
    assert (job.model_id, job.model_sha256, job.model_file) == (None, None, None)


@pytest.mark.parametrize("changes, words", [
    ({"model": {"id": "9c4a", "file": "model.json", "sha256": "a" * 64}}, "create job with a model"),
    ({"holds": {"items": []}}, "create job with holds"),
    ({"mode": "rebuild"}, "not one of create"),
    ({"mode": "update"}, "not one of create"),  # an update is a job without a mode
    ({"mode": ...}, "no id"),  # without mode a job is an update, and an update needs its model
])
def test_refuses_a_create_job_that_is_not_one(tmp_path, changes, words):
    with pytest.raises(fmt.JobError, match=words):
        fmt.read_job(create_bundle(tmp_path, **changes) / "job.json")


def test_a_create_job_with_a_model_fails_without_another_try(tmp_path, monkeypatch, one_panel_wall):
    fake = Stages(monkeypatch, one_panel_wall)
    assert not go(tmp_path, model={"id": "9c4a", "file": "model.json", "sha256": "a" * 64})
    status = fmt.read_status(tmp_path / "work")
    assert status["state"] == "failed" and status["retryable"] is False and "with a model" in status["reason"]
    assert fake.ran == []


def test_a_one_panel_wall_with_kickboard_becomes_the_result_model(tmp_path, monkeypatch, one_panel_wall):
    fake = Stages(monkeypatch, one_panel_wall)
    assert go(tmp_path)
    assert fake.ran == run.CREATE_STAGES
    assert fake.ran.index("facets") + 1 == fake.ran.index("place")
    out = tmp_path / "work" / "out"
    placement = json.loads((out / "place" / "placement.json").read_text())
    found = json.loads((out / "facets" / "placement.json").read_text())
    assert placement["method"] == "scan" and placement["model_to_world"] == found["model_to_world"]
    made = (out / "place" / "model.json").read_bytes()
    assert made == (out / "facets" / "model.json").read_bytes()

    zipped = tmp_path / "work" / fmt.RESULT_ZIP
    doc = server_check(zipped)
    assert doc["model"] == {"sha256": hashlib.sha256(made).hexdigest()}
    assert doc["placement"] == {"method": "scan", "grade": "reference"}
    with zipfile.ZipFile(zipped) as archive:
        model = json.loads(json.loads(archive.read("place/model.json"))["Json"])
    assert model["world"]["frameSource"] == "features" and model["markers"] == []
    segments = [s["name"] for s in model["segments"]]
    assert segments[0] == "Main surface" and len(segments) == 2  # the panel and the kickboard
    assert abs(model["segments"][0]["measuredAngleDeg"] - 45) < 1


def test_a_stopped_create_job_goes_on_where_it_stopped(tmp_path, monkeypatch, one_panel_wall):
    fake = Stages(monkeypatch, one_panel_wall, fail={"ortho": RuntimeError("power cut")})
    assert not go(tmp_path)
    assert fmt.read_status(tmp_path / "work")["retryable"]
    fake.ran.clear()
    assert go(tmp_path)
    assert fake.ran == run.CREATE_STAGES[run.CREATE_STAGES.index("ortho"):]


@pytest.mark.parametrize("error, retry", [
    (RuntimeError("no climbing surface found in the scan; pass --wall-model or scan the wall again"), False),
    (RuntimeError("two separate surfaces could be the main wall (9.0 and 8.0 m2); scan one wall"), False),
    (MemoryError(), True),
])
def test_a_scan_without_one_wall_is_not_retried(tmp_path, monkeypatch, one_panel_wall, error, retry):
    Stages(monkeypatch, one_panel_wall)
    monkeypatch.setattr(findfacets, "find_surfaces", lambda *a: (_ for _ in ()).throw(error))
    assert not go(tmp_path)
    status = fmt.read_status(tmp_path / "work")
    assert status["stage"] == "facets" and status["retryable"] is retry


def test_status_counts_the_create_stages(tmp_path, monkeypatch, one_panel_wall):
    Stages(monkeypatch, one_panel_wall)
    seen = []
    real = run.status
    monkeypatch.setattr(run, "status", lambda work, state, **f: (seen.append(f.get("count")), real(work, state, **f)))
    assert go(tmp_path)
    assert set(filter(None, seen)) == {len(run.CREATE_STAGES)}
    assert "facets" in run.CREATE_STAGES and "facets" not in run.STAGES


def test_pack_refuses_a_model_that_is_not_the_one_found(tmp_path, monkeypatch, one_panel_wall):
    Stages(monkeypatch, one_panel_wall)
    assert go(tmp_path)
    out, job = tmp_path / "work" / "out", fmt.read_job(tmp_path / "bundle" / "job.json")
    (out / "place" / "model.json").write_text('{"Json": "{}"}')
    with pytest.raises(result.ResultError, match="not the model found in this scan"):
        result.build(out, job, None, "v", tmp_path / "again.zip")
    (out / ".done" / "place.json").unlink()
    with pytest.raises(result.ResultError, match="not the one found in this scan"):
        result.build(out, job, None, "v", tmp_path / "again.zip")


def test_a_create_bundle_holds_only_job_json(tmp_path):
    def zipped(names):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for name in names:
                archive.writestr(name, "{}")
        path = tmp_path / "bundle.zip"
        path.write_bytes(data.getvalue())
        return path
    target = tmp_path / "unpacked"
    transfer.unpack_bundle(zipped(["job.json", "model.json"]), target)
    assert (target / "model.json").exists()
    transfer.unpack_bundle(zipped(["job.json"]), target)
    assert (target / "job.json").exists() and not (target / "model.json").exists()
    with pytest.raises(fmt.JobError, match="the job bundle holds"):
        transfer.unpack_bundle(zipped(["model.json"]), target)
