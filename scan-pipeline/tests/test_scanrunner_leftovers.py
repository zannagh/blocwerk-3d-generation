"""What stays on the runner after a job, and when it goes: only what its server has no job for any more."""

import os
import subprocess
import threading

import pytest

from fake_runner_server import FakeServer, KEY
from runner_fixture import SCAN, run_job, serve, setup, state  # noqa: F401  (setup is a fixture)
from scanpipe import docker_runner
from scanpipe.scanrunner import api as runner_api, leftovers, loop

DAY = 86400.0
NOW = 2_000_000_000.0
A, B = "6f1e0000-0000-4000-8000-000000000001", "6f1e0000-0000-4000-8000-000000000002"


class Server:
    """Answers which scans are waiting, or fails."""

    def __init__(self, *waiting, error=None):
        self.waiting, self.error, self.asked = set(waiting), error, []

    def waiting_scans(self, ids):
        self.asked.append(ids)
        if self.error:
            raise self.error
        return self.waiting


@pytest.fixture
def volumes(monkeypatch):
    """The output folders whose volumes were removed; `fail` makes Docker not answer."""
    class Volumes(list):
        fail = False

        def remove(self, out):
            if self.fail:
                raise RuntimeError("Docker does not answer")
            self.append(out)
            return []
    found = Volumes()
    monkeypatch.setattr(leftovers, "remove_volumes", lambda out: found.remove(out))
    return found


def scan(root, name, age):
    """A work folder whose newest file is `age` seconds old."""
    folder = root / f"scan-{name}"
    (folder / "scan" / "photos").mkdir(parents=True)
    file = folder / "scan" / "photos" / "p01.heic"
    file.write_bytes(b"x")
    for path in (file, file.parent, folder / "scan", folder):
        os.utime(path, (NOW - age, NOW - age))
    return folder


def test_a_scan_goes_with_its_volumes_when_it_is_old_and_its_server_has_no_job_for_it(tmp_path, volumes):
    over, waiting = scan(tmp_path, A, 4 * DAY), scan(tmp_path, B, 4 * DAY)
    server = Server(B)
    assert leftovers.sweep(tmp_path, server, now=NOW) == [over.name]
    assert server.asked == [[A, B]] and volumes == [over / "out"]
    assert [f.name for f in tmp_path.iterdir()] == [waiting.name]


def test_a_newer_scan_is_not_even_asked_about(tmp_path, volumes):
    young, touched = scan(tmp_path, A, 3 * DAY - 60), scan(tmp_path, B, 9 * DAY)
    os.utime(touched / "scan" / "photos" / "p01.heic", (NOW - 60, NOW - 60))
    server = Server()
    assert leftovers.sweep(tmp_path, server, now=NOW) == [] and server.asked == []
    assert young.exists() and touched.exists()


@pytest.mark.parametrize("answer", [401, 404, 410, 429, 500, 503])
def test_a_server_that_does_not_answer_the_question_keeps_everything(tmp_path, volumes, answer):
    folder, fake = scan(tmp_path, A, 99 * DAY), state()
    fake.answers["/api/runners/scans/waiting"] = [answer]
    with FakeServer(fake) as server:
        assert leftovers.sweep(tmp_path, runner_api.Api(server.url, KEY), now=NOW) == []
    assert (folder / "scan" / "photos" / "p01.heic").exists() and volumes == []


def test_an_answer_cut_off_in_the_middle_keeps_everything(tmp_path, volumes):
    folder, fake = scan(tmp_path, A, 99 * DAY), state()
    fake.cut_calls["/api/runners/scans/waiting"] = 200
    with FakeServer(fake) as server:
        assert leftovers.sweep(tmp_path, runner_api.Api(server.url, KEY), now=NOW) == []
    assert folder.exists() and volumes == [] and not fake.cut_calls


@pytest.mark.parametrize("answer", [None, {}, [], {"waiting": None}, {"waiting": [1]}])
def test_an_answer_that_names_no_scans_keeps_everything(tmp_path, volumes, monkeypatch, answer):
    folder, api = scan(tmp_path, A, 99 * DAY), runner_api.Api("https://localhost", KEY)
    monkeypatch.setattr(api, "call", lambda *args, **kwargs: answer)
    assert leftovers.sweep(tmp_path, api, now=NOW) == [] and folder.exists()


def test_a_server_that_is_away_keeps_everything(tmp_path, volumes):
    folder = scan(tmp_path, A, 99 * DAY)
    assert leftovers.sweep(tmp_path, runner_api.Api("http://127.0.0.1:9", KEY), now=NOW) == [] and folder.exists()


def test_nothing_else_is_touched_and_no_link_is_followed(tmp_path, volumes):
    root, outside = tmp_path / "jobs", scan(tmp_path / "elsewhere", A, 9 * DAY)
    named = scan(root, "by-hand", 9 * DAY)
    (root / f"scan-{B}").symlink_to(outside)
    (tmp_path / "linked").symlink_to(outside.parent)
    assert leftovers.sweep(root, Server(), now=NOW) == [] and leftovers.sweep(tmp_path / "linked", Server(), now=NOW) == []
    assert leftovers.sweep(tmp_path / "none", Server(), now=NOW) == []
    assert named.exists() and (outside / "scan" / "photos" / "p01.heic").exists() and volumes == []


def test_when_docker_does_not_answer_the_pictures_go_and_the_name_stays_for_the_next_look(tmp_path, volumes):
    folder, volumes.fail = scan(tmp_path, A, 9 * DAY), True
    assert leftovers.sweep(tmp_path, Server(), now=NOW) == []
    left = tmp_path / f"removing-scan-{A}"
    assert not folder.exists() and list(left.iterdir()) == []
    volumes.fail = False
    leftovers.sweep(tmp_path, Server(error=ValueError("not asked again")), now=NOW)
    assert not left.exists() and volumes == [folder / "out"]


def test_a_scan_that_came_back_keeps_its_volumes(tmp_path, volumes):
    folder, volumes.fail = scan(tmp_path, A, 9 * DAY), True
    leftovers.sweep(tmp_path, Server(), now=NOW)
    volumes.fail = False
    scan(tmp_path, A, 0)
    leftovers.sweep(tmp_path, Server(A), now=NOW)
    assert volumes == [] and [f.name for f in tmp_path.iterdir()] == [folder.name]


def test_a_delivered_job_takes_its_volumes_along(setup, volumes):  # noqa: F811
    assert run_job(state(), setup) == "delivered"
    assert volumes == [setup.root / f"scan-{SCAN.lower()}" / "out"] and list(setup.root.iterdir()) == []


@pytest.mark.parametrize("held", [False, True])
def test_the_loop_looks_before_the_first_claim_but_never_beside_a_running_job(setup, tmp_path, monkeypatch, held):  # noqa: F811
    seen = []
    monkeypatch.setattr(leftovers, "sweep", lambda root, api, keep: seen.append((root.parent, api.server, keep)))
    monkeypatch.setattr(loop.BusyLock, "held", lambda self: held)
    with FakeServer(state()) as server:
        serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert seen == ([] if held else [(setup.root, server.url, setup.keep)])


def test_an_old_scan_whose_job_is_still_queued_is_used_again(setup, tmp_path, monkeypatch):  # noqa: F811
    fake = state()
    fake.waiting = [SCAN]
    with FakeServer(fake) as server:
        root = setup.root / server.url.removeprefix("http://").replace(":", "_")
        kept = scan(root, SCAN.lower(), 0) / "scan" / "photos" / "p 01.heic"
        kept.write_bytes(b"photo")
        for path in [kept, *kept.parents][:4] + [kept.with_name("p01.heic")]:
            os.utime(path, (NOW / 2, NOW / 2))
        serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert fake.asked == [[SCAN.lower()]] and fake.results
    assert "photos/p 01.heic" not in [name for name, _ in fake.ranges]


def docker(monkeypatch, names, code=0):
    """A docker client with these volumes; the calls that remove something."""
    calls = []

    def run(command, **kwargs):
        if command[1] in ("rm", "volume") and "rm" in command:
            calls.append(command[1:])
        out = "\n".join(names) if command[1:3] == ["volume", "ls"] else "c1" if command[1] == "ps" else ""
        if code:
            raise subprocess.CalledProcessError(code, command)
        return subprocess.CompletedProcess(command, 0, stdout=out)
    monkeypatch.setattr(docker_runner, "find_docker", lambda: "docker")
    monkeypatch.setattr(docker_runner.subprocess, "run", run)
    return calls


def test_only_the_volumes_of_that_output_folder_are_removed(tmp_path, monkeypatch):
    out = tmp_path / "scan-a" / "out"
    mark, other = docker_runner.run_mark(out), docker_runner.run_mark(tmp_path / "scan-b" / "out")
    mine = [f"scanpipe-E5FC2C2F-{stage}-{mark}" for stage in ("sfm", "dense")]
    calls = docker(monkeypatch, [*mine, f"scanpipe-E5FC2C2F-sfm-{other}", f"my-scanpipe-x-{mark}"])
    assert docker_runner.remove_volumes(out) == mine
    assert calls == [c for name in mine for c in (["rm", "-f", "c1"], ["volume", "rm", "-f", name])]


def test_a_docker_that_refuses_is_said(tmp_path, monkeypatch):
    docker(monkeypatch, [], code=1)
    with pytest.raises(RuntimeError):
        docker_runner.remove_volumes(tmp_path)
