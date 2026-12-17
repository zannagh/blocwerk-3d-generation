"""The Docker runner against a stand-in client that keeps volumes as folders and runs the container's tar and mkdir
on them."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from scanpipe import bench, cli, docker_runner, stages, surface
from scanpipe.docker_runner import DockerRunner
from scanpipe.runner import LocalRunner

STAND_IN = '''#!{python}
import json, os, shutil, subprocess, sys
from pathlib import Path
store = Path({store!r})
args = sys.argv[1:]
with open(store / "calls.jsonl", "a") as handle:
    handle.write(json.dumps(args) + "\\n")
if args[0] == "version":
    sys.exit(0)
if args[0] == "ps":
    print(os.environ.get("STAND_IN_PS", ""))
    sys.exit(0)
if args[0] == "rm":
    sys.exit(0)
if args[0] == "volume":
    folder = store / args[-1]
    if args[1] == "create":
        folder.mkdir()
    elif os.environ.get("STAND_IN_RM_FAILS"):
        sys.exit(1)
    else:
        shutil.rmtree(folder, ignore_errors=True)
    sys.exit(0)
volume = args[args.index("-v") + 1].split(":")[0]
entry = args.index("--entrypoint")
program, rest = args[entry + 1], args[entry + 3:]
if program == "bash":
    print("PEAKS 1234 2147483648")
    sys.exit(int(os.environ.get("STAND_IN_RC", "0")))
if program == "tar" and os.environ.get("STAND_IN_TAR_FAILS"):
    print("docker: Error response from daemon: no such volume", file=sys.stderr)
    sys.exit(125)
rest = [str(store / volume) if a == "/work" else a for a in rest]
sys.exit(subprocess.run([program, *rest], cwd=store / volume).returncode)
'''


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = tmp_path / "engine"
    store.mkdir()
    path = tmp_path / "docker"
    path.write_text(STAND_IN.format(python=sys.executable, store=str(store)), encoding="utf-8")
    path.chmod(0o755)
    monkeypatch.setenv("SCAN_DOCKER", str(path))
    return store


def calls(store):
    return [json.loads(line) for line in (store / "calls.jsonl").read_text().splitlines()]


def job(tmp_path):
    (tmp_path / "keyframes").mkdir()
    (tmp_path / "keyframes" / "a.jpg").write_bytes(b"picture")
    work = tmp_path / "sfm"
    work.mkdir()
    (work / "images").symlink_to(tmp_path / "keyframes", target_is_directory=True)
    (work / "pairs.txt").write_text("a a\n")
    return work


def test_pushed_links_arrive_as_files_and_results_come_back(client, tmp_path):
    work = job(tmp_path)
    runner = DockerRunner(work, "job", "image:tag")
    runner.reset()
    runner.mkdir("sparse/0")
    runner.push("images", "pairs.txt")
    volume = client / "scanpipe-job"
    assert not (volume / "images").is_symlink() and (volume / "images" / "a.jpg").read_bytes() == b"picture"
    (volume / "sparse" / "0" / "points.bin").write_bytes(b"model" * 5000)
    runner.pull("sparse")
    assert (work / "sparse" / "0" / "points.bin").read_bytes() == b"model" * 5000
    runner.cleanup()
    assert not volume.exists()


def test_a_reset_empties_the_volume(client, tmp_path):
    runner = DockerRunner(job(tmp_path), "job", "image:tag")
    runner.reset()
    (client / "scanpipe-job" / "db.db").write_bytes(b"old")
    runner.reset()
    assert list((client / "scanpipe-job").iterdir()) == []


def test_colmap_runs_offline_with_the_gpu_and_records_the_peaks(client, tmp_path):
    runner = DockerRunner(job(tmp_path), "job", "image:tag")
    runner.colmap("feature_extractor", "--database_path", "db.db", log="sfm.log")
    call = calls(client)[-1]
    assert call[:6] == ["run", "--rm", "--pull", "never", "--network", "none"]
    assert call[call.index("--gpus") + 1] == "all" and call[-3:] == ["feature_extractor", "--database_path", "db.db"]
    assert runner.peaks == {"vram_mib": 1234, "colmap_ram_gb": 2.0}


def test_a_failing_colmap_or_a_missing_result_raises(client, tmp_path, monkeypatch):
    runner = DockerRunner(job(tmp_path), "job", "image:tag")
    runner.reset()
    with pytest.raises(subprocess.CalledProcessError) as missing:
        runner.pull("nothing-there")
    assert missing.value.returncode != 0
    monkeypatch.setenv("STAND_IN_RC", "3")
    with pytest.raises(subprocess.CalledProcessError) as failed:
        runner.colmap("global_mapper")
    assert failed.value.returncode == 3


def test_no_reachable_engine_is_said_plainly(monkeypatch):
    monkeypatch.setenv("SCAN_DOCKER", "/nowhere/docker")
    with pytest.raises(SystemExit, match="no docker client"):
        docker_runner.find_docker()


def test_the_image_option_picks_the_runner_and_enables_dense(client, tmp_path):
    package = type("P", (), {"scan_id": "ABCDEF12-0000"})()
    one = stages.Context(package=package, out=tmp_path / "a", colmap_image="image:tag")
    two = stages.Context(package=package, out=tmp_path / "b", colmap_image="image:tag")
    runner = one.runner("sfm")
    assert isinstance(runner, DockerRunner) and runner.gpu and runner.volume.startswith("scanpipe-ABCDEF12-sfm-")
    assert runner.volume != two.runner("sfm").volume
    assert stages.STAGES["dense"].applies(one)
    assert not stages.STAGES["dense"].applies(stages.Context(package=package, out=tmp_path))


def test_the_two_places_for_colmap_exclude_each_other():
    with pytest.raises(SystemExit):
        cli.parse(["scan", "--out", "o", "--gpu-host", "--colmap-image", "image:tag"])


def sheet(step=0.02):
    """Points of a flat square metre, facing +z."""
    x, y = np.meshgrid(np.arange(0, 1, step), np.arange(0, 1, step))
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)))
    pcd.normals = o3d.utility.Vector3dVector(np.tile((0.0, 0.0, 1.0), (x.size, 1)))
    return pcd


def test_the_poisson_mesher_goes_through_the_runner_with_paths_inside_the_job(tmp_path):
    done = []

    class Mesher:
        workdir = tmp_path

        def __getattr__(self, name):
            return lambda *args, **kwargs: done.append((name, args))

        def colmap(self, *args, log=None):
            done.append(("colmap", args))
            box = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 0.001)
            o3d.io.write_triangle_mesh(str(tmp_path / "poisson-raw.ply"), box.subdivide_midpoint(5))

    mesh = surface.combine(sheet(), o3d.geometry.PointCloud(), Mesher())
    assert [name for name, _ in done] == ["reset", "push", "colmap", "pull"]
    assert done[1][1] == ("poisson-input.ply",) and done[3][1] == ("poisson-raw.ply",)
    assert done[2][1][:5] == ("poisson_mesher", "--input_path", "poisson-input.ply", "--output_path", "poisson-raw.ply")
    assert len(mesh.triangles) > 0


@pytest.mark.parametrize("image,keep,removed", [("image:tag", False, 1), ("image:tag", True, 0), (None, False, 0)])
def test_the_surface_stage_meshes_in_the_image_when_one_is_given(client, tmp_path, monkeypatch, image, keep, removed):
    used = []
    monkeypatch.setattr(surface, "run", lambda package, out, mesher: used.append(mesher) or {})
    package = type("P", (), {"scan_id": "ABCDEF12-0000"})()
    ctx = stages.Context(package=package, out=tmp_path / "out", colmap_image=image, keep_remote=keep,
                         gpu_host=image is None)  # with --gpu-host the mesher stays on this machine
    stages.STAGES["surface"](ctx)
    assert type(used[0]) is (DockerRunner if image else LocalRunner) and used[0].workdir == tmp_path / "out" / "surface"
    log = client / "calls.jsonl"
    assert sum(c[:2] == ["volume", "rm"] for c in (calls(client) if log.exists() else [])) == removed


def test_a_push_keeps_the_message_and_exit_code_of_a_refusing_docker(client, tmp_path, monkeypatch):
    work = job(tmp_path)
    (tmp_path / "keyframes" / "big.jpg").write_bytes(os.urandom(8 * 2 ** 20))  # more than the pipe holds
    monkeypatch.setenv("STAND_IN_TAR_FAILS", "1")
    with pytest.raises(subprocess.CalledProcessError) as refused:
        DockerRunner(work, "job", "image:tag").push("images")
    assert refused.value.returncode == 125 and "no such volume" in refused.value.stderr


def test_the_volume_is_named_after_the_real_path_of_the_output(client, tmp_path):
    package = type("P", (), {"scan_id": "ABCDEF12-0000"})()
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    by_link = stages.Context(package=package, out=tmp_path / "link", colmap_image="image:tag")
    by_path = stages.Context(package=package, out=tmp_path / "real", colmap_image="image:tag")
    assert by_link.mesher("sfm").volume == by_path.mesher("sfm").volume


def test_docker_runs_are_recorded_as_their_own_kind_of_host(tmp_path):
    package = type("P", (), {"scan_id": "ABCDEF12-0000"})()
    docker = stages.Context(package=package, out=tmp_path, colmap_image="image:tag")
    remote = stages.Context(package=package, out=tmp_path, gpu_host=True)
    assert [docker.host_of(n) for n in ("sfm", "dense", "surface", "poses")][:3] == ["docker"] * 3
    assert docker.host_of("poses") not in ("docker", "gpu-host") and remote.host_of("sfm") == "gpu-host"
    row = bench.record(tmp_path, "it", "sfm", 1.0, "docker", {}, {})
    assert row["ran_on"].startswith("Docker image on ") and row["ran_on"] != bench.local_label()
    assert bench.record(tmp_path, "it", "sfm", 1.0, "gpu-host", {}, {})["ran_on"] == bench.GPU_LABEL
    assert bench.record(tmp_path, "it", "poses", 1.0, "here", {}, {})["ran_on"] == bench.local_label()


@pytest.mark.parametrize("name,module", [("sfm", "sfm"), ("dense", "dense"), ("surface", "surface")])
@pytest.mark.parametrize("keep,removed", [(False, 1), (True, 0)])
def test_the_volume_goes_even_when_the_stage_fails(client, tmp_path, monkeypatch, name, module, keep, removed):
    def boom(*args, **kwargs):
        raise RuntimeError("stage failed")

    monkeypatch.setattr(getattr(stages, module), "run", boom)
    package = type("P", (), {"scan_id": "ABCDEF12-0000"})()
    ctx = stages.Context(package=package, out=tmp_path / "out", colmap_image="image:tag", keep_remote=keep)
    with pytest.raises(RuntimeError, match="stage failed"):
        stages.STAGES[name](ctx)
    assert sum(c[:2] == ["volume", "rm"] for c in calls(client)) == removed


def test_a_volume_that_will_not_go_does_not_hide_the_stage_error(client, tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("stage failed")

    monkeypatch.setattr(stages.sfm, "run", boom)
    monkeypatch.setenv("STAND_IN_RM_FAILS", "1")
    package = type("P", (), {"scan_id": "ABCDEF12-0000"})()
    ctx = stages.Context(package=package, out=tmp_path / "out", colmap_image="image:tag")
    with pytest.raises(RuntimeError, match="stage failed"):
        stages.STAGES["sfm"](ctx)
    assert "could not remove the job's data" in capsys.readouterr().err


def run_sampled(tmp_path, colmap_rc, *args):
    """The sampling script under real bash, with a colmap and an nvidia-smi that are scripts of their own."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "colmap").write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{tmp_path}/args"\nsleep 0.5\nexit {colmap_rc}\n')
    (tools / "nvidia-smi").write_text("#!/bin/bash\necho 500\necho 900\n")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    Path("/tmp/vram").unlink(missing_ok=True)  # the script's own file; a run in a container starts without it
    with open(tmp_path / "stdout", "w") as stdout:  # a file: the sampler's last sleep must not hold a pipe open
        code = subprocess.run(["bash", "-c", docker_runner.SAMPLED, "colmap", *args], stdout=stdout,
                              env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}).returncode
    return code, (tmp_path / "stdout").read_text(), (tmp_path / "args").read_text().splitlines()


def test_the_sampling_script_passes_arguments_whole_and_reports_the_peaks(tmp_path):
    awkward = ["--database_path", "a b.db", "it's \"quoted\" $HOME `x`", "*"]
    code, out, seen = run_sampled(tmp_path, 0, *awkward)
    assert code == 0 and seen == awkward
    assert re.fullmatch(r"PEAKS 500 \d+\n", out)  # the first GPU's memory


def test_the_sampling_script_exits_with_colmaps_code_and_still_reports(tmp_path):
    code, out, _ = run_sampled(tmp_path, 7, "global_mapper")
    assert code == 7 and out.startswith("PEAKS 500 ")


def test_a_job_lists_the_sizes_of_its_files_and_removes_some(client, tmp_path):
    runner = DockerRunner(job(tmp_path), "job", "image:tag")
    runner.reset()
    maps = client / "scanpipe-job" / "mvs"
    maps.mkdir()
    (maps / "a.bin").write_bytes(b"x" * 120)
    (maps / "b.bin").write_bytes(b"")
    (maps / "inner").mkdir()
    assert runner.sizes("mvs") == {"a.bin": 120, "b.bin": 0} and runner.sizes("nowhere") == {}
    runner.remove("mvs/a.bin", "mvs/b.bin", "mvs/never-there.bin")
    assert runner.sizes("mvs") == {}


def test_a_stopped_jobs_containers_are_found_by_label_and_removed(client, tmp_path, monkeypatch):
    runner = DockerRunner(job(tmp_path), "job", "image:tag")
    runner.reset()
    runner.mkdir("x")
    run = next(c for c in calls(client) if c[0] == "run")
    assert run[run.index("--label") + 1] == "scanpipe.job=scanpipe-job"
    monkeypatch.setenv("STAND_IN_PS", "abc123\ndef456")
    assert runner.remove_containers() == ["abc123", "def456"]
    assert ["ps", "-aq", "--filter", "label=scanpipe.job=scanpipe-job"] in calls(client)
    assert ["rm", "-f", "abc123", "def456"] in calls(client)
    monkeypatch.setenv("STAND_IN_PS", "")
    assert runner.remove_containers() == []
