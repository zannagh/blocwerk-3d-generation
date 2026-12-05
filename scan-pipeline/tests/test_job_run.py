"""A job run with stand-in stages: which stages run, what status.json says, what a failure reports, and that a
stopped job goes on where it stopped."""

import os
import signal
import subprocess

import pytest

from job_fixture import bundle, output, scan, server_check
from scanpipe import stages
from scanpipe.job import cli as job_cli, format as fmt, run


class Stages:
    """Stand-ins for every stage: record what ran with which options; `viewer` writes a whole output."""

    def __init__(self, monkeypatch, fail=None):
        self.ran, self.contexts, self.fail, self.released = [], [], fail or {}, []
        self.place_inputs = stages.STAGES["place"].inputs  # the real one: pack checks the model place used
        for name in list(stages.STAGES):
            monkeypatch.setitem(stages.STAGES, name, self.make(name))
        self.checks = []
        monkeypatch.setattr(run, "check_image", lambda image: self.checks.append(image) or "docker")
        monkeypatch.setattr(run, "release_volumes", lambda ctx: self.released.append(ctx.out))
        monkeypatch.setattr(run.version, "describe", lambda: "scan-process test")

    def make(self, name):
        def fn(ctx):
            self.ran.append(name)
            self.contexts.append((name, ctx.resume_dense))
            if name in self.fail:
                error = self.fail.pop(name)
                if error == "SIGTERM":
                    os.kill(os.getpid(), signal.SIGTERM)
                raise error
            if name == "viewer":
                output(ctx.out)
            return {}
        fn.applies, fn.intact = (lambda ctx: True), (lambda ctx: True)
        fn.inputs = self.place_inputs if name == "place" else (lambda ctx: None)
        return fn


def go(tmp_path, **changes):
    return run.run(bundle(tmp_path, **changes), scan(tmp_path), tmp_path / "work", "colmap/colmap:test")


def test_runs_the_job_stages_and_writes_the_zip(tmp_path, monkeypatch):
    fake = Stages(monkeypatch)
    assert go(tmp_path)
    assert fake.ran == run.STAGES
    assert not set(fake.ran) & {"eval-poses", "eval-surface", "facets", "panels"}
    status = fmt.read_status(tmp_path / "work")
    assert status["state"] == "succeeded" and status["files"] == 15
    assert server_check(tmp_path / "work" / "result.zip")["pipelineVersion"] == "scan-process test"
    assert fake.released == [tmp_path / "work" / "out"]


def test_passes_the_jobs_options(tmp_path, monkeypatch):
    seen = {}
    fake = Stages(monkeypatch)
    viewer = stages.STAGES["viewer"]

    def capture(ctx):
        seen.update(photos=[p.name for p in ctx.photos], panels=ctx.photo_panels, markers=ctx.place_by_markers,
                    keep=ctx.keep_remote, image=ctx.colmap_image, model=ctx.wall_model.name)
        return viewer(ctx)
    capture.applies, capture.inputs, capture.intact = viewer.applies, viewer.inputs, viewer.intact
    monkeypatch.setitem(stages.STAGES, "viewer", capture)
    photos = [{"file": "photos/p02.jpg", "name": "p02", "col": 1, "row": 0},
              {"file": "photos/p01.heic", "name": "p01", "col": 0, "row": 0}]
    assert go(tmp_path, photos=photos)
    assert seen == {"photos": ["p01.heic", "p02.jpg"], "panels": {"p01": (0, 0), "p02": (1, 0)}, "markers": True,
                    "keep": True, "image": "colmap/colmap:test", "model": "model.json"}
    assert fake.ran[-1] == "viewer"


def test_a_stopped_job_goes_on_where_it_stopped(tmp_path, monkeypatch):
    fake = Stages(monkeypatch, fail={"ortho": RuntimeError("power cut")})
    assert not go(tmp_path)
    status = fmt.read_status(tmp_path / "work")
    assert status["state"] == "failed" and status["stage"] == "ortho" and status["retryable"]
    assert status["reason"] == "ortho: power cut"
    assert fake.released == []  # the volumes stay for the next try
    fake.ran.clear()
    assert go(tmp_path)
    assert fake.ran == run.STAGES[run.STAGES.index("ortho"):]


def test_dense_resumes_unless_sfm_ran_again(tmp_path, monkeypatch):
    fake = Stages(monkeypatch, fail={"dense": RuntimeError("cut")})
    assert not go(tmp_path)
    assert ("dense", False) in fake.contexts  # sfm ran in this try: start the depth maps clean
    fake.contexts.clear()
    assert go(tmp_path)
    assert ("dense", True) in fake.contexts


def test_reports_progress_per_stage(tmp_path, monkeypatch):
    seen = []
    Stages(monkeypatch)
    real = run.status
    monkeypatch.setattr(run, "status", lambda work, state, **f: (seen.append((state, f.get("stage"))),
                                                                  real(work, state, **f)))
    go(tmp_path)
    assert seen[0] == ("running", "start") and seen[-2] == ("running", "pack") and seen[-1] == ("succeeded", None)
    assert [s for _, s in seen[1:-2]] == run.STAGES


@pytest.mark.parametrize("error, retry", [
    (SystemExit("[place] refused, nothing placed: size off by 3 %"), False),
    (SystemExit("[colmap] the image colmap/colmap:test is not on this machine: docker pull colmap/colmap:test"),
     True),
    (SystemExit("[colmap] no docker client reaches an engine; is Docker running?"), True),
    (SystemExit("[dense] 12 of 800 depth/normal maps are missing"), True),
    (MemoryError(), True),
])
def test_says_whether_another_try_may_help(tmp_path, monkeypatch, error, retry):
    Stages(monkeypatch, fail={"place": error})
    assert not go(tmp_path)
    status = fmt.read_status(tmp_path / "work")
    assert status["retryable"] is retry and status["reason"].startswith("place: ")


@pytest.mark.parametrize("stage, error, retry", [
    ("sfm", RuntimeError("the mapper registered 12 of 2253 keyframes"), False),
    ("poses", ValueError("too few registered keyframes"), False),
    ("sfm", subprocess.CalledProcessError(139, ["docker"]), True),
    ("sfm", SystemExit("[colmap] no docker client reaches an engine"), True),
    ("ortho", RuntimeError("x"), True),
])
def test_a_scene_that_cannot_be_solved_is_not_retried(tmp_path, monkeypatch, stage, error, retry):
    Stages(monkeypatch, fail={stage: error})
    assert not go(tmp_path)
    assert fmt.read_status(tmp_path / "work")["retryable"] is retry


def test_sigterm_leaves_a_failed_status_to_go_on_from(tmp_path, monkeypatch):
    fake = Stages(monkeypatch, fail={"ortho": "SIGTERM"})
    removed = []
    monkeypatch.setattr(run, "remove_containers", lambda ctx: removed.append(ctx.out))
    assert not go(tmp_path)
    status = fmt.read_status(tmp_path / "work")
    assert status["state"] == "failed" and status["retryable"] and "signal" in status["reason"]
    assert signal.getsignal(signal.SIGTERM) is not run.interrupt
    assert removed == [tmp_path / "work" / "out"]  # COLMAP containers of the job do not outlive it
    fake.ran.clear()
    assert go(tmp_path) and fake.ran[0] == "ortho"


def test_status_lists_adopted_stages(tmp_path, monkeypatch):
    Stages(monkeypatch)
    (tmp_path / "work" / "out").mkdir(parents=True)
    (tmp_path / "work" / "out" / "adopted.json").write_text('{"stages": {"keyframes": "marked", "sfm": "trusted"}}')
    assert go(tmp_path)
    assert fmt.read_status(tmp_path / "work")["adopted"] == {"keyframes": "marked", "sfm": "trusted"}


def test_a_failed_command_reports_its_last_log_line(tmp_path, monkeypatch):
    Stages(monkeypatch, fail={"sfm": subprocess.CalledProcessError(137, ["/usr/bin/docker", "run"])})
    log = tmp_path / "work" / "out" / "sfm" / "sfm.log"
    log.parent.mkdir(parents=True)
    log.write_text("$ docker run\nKilled: out of memory\n\n", encoding="utf-8")
    assert not go(tmp_path)
    assert fmt.read_status(tmp_path / "work")["reason"] == "sfm: docker exited with 137: Killed: out of memory"


@pytest.mark.parametrize("make, words", [
    (lambda tmp: (tmp / "bundle" / "model.json").write_text("{}"), "not the job's model"),
    (lambda tmp: (tmp / "scan" / "photos" / "p02.jpg").unlink(), "photos/p02.jpg"),
    (lambda tmp: (tmp / "scan" / "manifest.json").write_text('{"scanId": "x", "frames": []}'), "of scan x"),
    (lambda tmp: (tmp / "scan" / "manifest.json").write_text('{"scanId": "x"}'), "manifest cannot be read"),
    (lambda tmp: (tmp / "scan" / "manifest.json").write_text('{'), "manifest cannot be read"),
])
def test_refuses_inputs_that_do_not_belong_to_the_job(tmp_path, monkeypatch, make, words):
    fake = Stages(monkeypatch)
    folder, scanned = bundle(tmp_path), scan(tmp_path)
    make(tmp_path)
    assert not run.run(folder, scanned, tmp_path / "work", "img")
    status = fmt.read_status(tmp_path / "work")
    assert words in status["reason"] and status["retryable"] is False and fake.ran == []


def test_cli_exit_codes(tmp_path, monkeypatch):
    Stages(monkeypatch, fail={"surface": RuntimeError("x")})
    args = ["run", "--bundle", str(bundle(tmp_path)), "--scan", str(scan(tmp_path)), "--work",
            str(tmp_path / "work"), "--colmap-image", "img"]
    assert job_cli.main(args) == 1
    assert job_cli.main(args) == 0
    assert job_cli.main(["pack", "--bundle", str(tmp_path / "bundle"), "--work", str(tmp_path / "work")]) == 0
    assert job_cli.main(["pack", "--bundle", str(tmp_path / "bundle"), "--work", str(tmp_path / "none")]) == 1


def test_docker_is_checked_only_when_a_colmap_stage_runs(tmp_path, monkeypatch):
    fake = Stages(monkeypatch, fail={"ortho": RuntimeError("x")})
    assert not go(tmp_path)
    assert fake.checks == ["colmap/colmap:test"]
    assert go(tmp_path)  # sfm, dense and surface are done: no Docker needed
    assert fake.checks == ["colmap/colmap:test"]
