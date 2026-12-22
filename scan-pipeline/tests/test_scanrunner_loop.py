"""The scan runner's loop: instances taking turns, the busy lock, readiness, claims it hands back, the API's
refusals and the heartbeat."""

import json
import os
import socket
import threading
from pathlib import Path

import pytest

from fake_runner_server import JOB, KEY, FakeServer
from runner_fixture import SCAN, key_file, serve, setup, state
from scanpipe.scanrunner import api as runner_api, busy, instances as runner_instances, job as runner_job, loop
from scanpipe.scanrunner.busy import BusyLock


def test_the_hello_names_both_scan_capabilities():
    body = loop.hello_body()
    assert body["capabilities"] == ["process-scan", "process-scan-create"]


def test_a_heartbeat_survives_an_unexpected_error(monkeypatch):
    from scanpipe.scanrunner.heartbeat import Heartbeat

    class Api:
        calls = 0

        def progress(self, job, body):
            Api.calls += 1
            if Api.calls == 1:
                raise RuntimeError("a bug")
    with Heartbeat(Api(), JOB, lambda: {}, interval=0.05) as beat:
        deadline = __import__("time").monotonic() + 5
        while Api.calls < 3 and __import__("time").monotonic() < deadline:
            __import__("time").sleep(0.02)
    assert Api.calls >= 3 and not beat.lost.is_set()



def test_a_redirect_is_not_followed(tmp_path):
    fake = state()
    fake.answers["/api/runners/hello"] = [302]
    with FakeServer(fake) as server:
        with pytest.raises(runner_api.Rejected):
            runner_api.Api(server.url, KEY).hello({})
    assert ("GET", "/leak") not in fake.calls and ("POST", "/leak") not in fake.calls



def test_serve_takes_one_job_under_the_busy_lock(setup, tmp_path, monkeypatch):
    fake = state()
    with FakeServer(fake) as server:
        code, held, lock = serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    name = server.url.removeprefix("http://").replace(":", "_")
    assert code == 0 and held == [(f"{name}/{JOB}", setup.root / name / f"scan-{SCAN.lower()}")]
    assert not lock.path.exists() and fake.results
    assert ("POST", "/api/runners/hello") in fake.calls



def test_instances_take_turns(setup, tmp_path, monkeypatch):
    first, second = state(), state()
    first.claims = second.claims = 2
    stop = threading.Event()
    with FakeServer(first) as a, FakeServer(second) as b:
        monkeypatch.setattr(runner_job, "remove", lambda work: True)
        def after(self, original=runner_job.ScanJob.run):
            outcome = original(self)
            if len(first.results) + len(second.results) == 4:
                stop.set()
            return outcome
        monkeypatch.setattr(runner_job.ScanJob, "run", after)
        code, held, _ = serve([a, b], tmp_path, setup, monkeypatch, stop)
    hosts = [job.split("/")[0] for job, _ in held]
    assert code == 0 and len(hosts) == 4 and hosts[0] != hosts[1] and hosts[1] != hosts[2] and hosts[2] != hosts[3]



def test_an_instance_that_is_down_does_not_hold_up_another(setup, tmp_path, monkeypatch):
    down, up = state(), state()
    down.answers["/api/runners/hello"] = [503] * 50
    with FakeServer(down) as a, FakeServer(up) as b:
        code, held, _ = serve([a, b], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert code == 0 and up.results and not down.results



@pytest.mark.parametrize("path, status", [("/api/runners/hello", 200), ("/api/runners/claim", 200),
                                          ("/api/runners/claim", 503)])
def test_an_answer_cut_off_in_the_middle_does_not_end_the_runner(setup, tmp_path, monkeypatch, path, status):
    cut = state()
    cut.cut_calls[path] = status
    with FakeServer(cut) as server:
        code, held, _ = serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert code == 0 and not cut.cut_calls and cut.results


def test_an_instance_that_refuses_its_key_is_dropped(setup, tmp_path, monkeypatch):
    refused, fine = state(), state()
    with FakeServer(refused) as a, FakeServer(fine) as b:
        code, held, _ = serve([a, b], tmp_path, setup, monkeypatch, threading.Event(), keys={0: "bwr_wrong"},
                              once=True)
        assert code == 0 and fine.results
        code, _, _ = serve([a], tmp_path, setup, monkeypatch, threading.Event(), keys={0: "bwr_wrong"})
    assert code == 3



def test_instances_and_keys_from_the_command_line(tmp_path):
    good = key_file(tmp_path, "prod")
    found = loop.make([f"https://blocwerk.example={good}", f"https://staging.blocwerk.example/={good}"])
    assert [i.name for i in found] == ["blocwerk.example", "staging.blocwerk.example"]
    assert KEY not in repr(found)
    with pytest.raises(ValueError, match="twice"):
        loop.make([f"https://blocwerk.example={good}", f"https://blocwerk.example/={good}"])
    with pytest.raises(ValueError, match="no runner key"):
        loop.make([f"https://blocwerk.example={key_file(tmp_path, 'bad', 'nope')}"])
    with pytest.raises(ValueError, match="URL=KEYFILE"):
        loop.make(["https://blocwerk.example"])
    assert loop.run(["--instance", "https://blocwerk.example", "--work-root", str(tmp_path), "--colmap-image", "i"]) == 2



def test_the_busy_lock(tmp_path):
    lock = BusyLock(tmp_path / "busy.lock")
    lock.acquire("job-1")
    assert lock.holder()["job"] == "job-1" and lock.held()
    with pytest.raises(FileExistsError):
        BusyLock(lock.path).acquire("job-2")
    lock.release()
    assert not lock.path.exists()
    lock.path.write_text(json.dumps({"pid": 999999, "host": socket.gethostname()}))
    assert not lock.held()  # its process is gone (the GPU host was switched off)
    lock.acquire("job-3")
    assert lock.holder()["job"] == "job-3"
    lock.path.write_text(json.dumps({"pid": 1, "host": "other-machine"}))
    assert lock.held()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["busy.lock"]  # no temporary files left



@pytest.mark.parametrize("change", [{"boot": "another boot"}, {"started": "999"}])
def test_a_lock_of_a_reused_pid_is_stale(tmp_path, monkeypatch, change):
    """After a reboot the runner may get the pid of the lock's holder, its own included."""
    monkeypatch.setattr(busy, "boot_id", lambda: "this boot")
    monkeypatch.setattr(busy, "start_time", lambda pid: "123" if pid == os.getpid() else None)
    lock = BusyLock(tmp_path / "busy.lock")
    lock.acquire("before")
    assert lock.held()
    lock.path.write_text(json.dumps({**lock.holder(), **change}))
    assert not lock.held()
    lock.acquire("after")
    assert lock.holder()["job"] == "after"



def test_a_lock_taken_over_twice_is_taken_by_one(tmp_path):
    lock = BusyLock(tmp_path / "busy.lock")
    lock.path.write_text(json.dumps({"pid": 999999, "host": socket.gethostname()}))
    lock.acquire("first")
    with pytest.raises(FileExistsError):
        BusyLock(lock.path).acquire("second")  # it saw the lock stale too, but the first took it
    assert lock.holder()["job"] == "first"



def test_ready_says_why_not(tmp_path, monkeypatch):
    lock = BusyLock(tmp_path / "busy.lock")
    monkeypatch.setattr(loop, "check_image", lambda image: (_ for _ in ()).throw(SystemExit("[colmap] no docker")))
    assert loop.ready("img", lock, tmp_path, 0) == "[colmap] no docker"
    monkeypatch.setattr(loop, "check_image", lambda image: "docker")
    assert loop.ready("img", lock, tmp_path / "not" / "yet", 0) is None
    assert "GB free under" in loop.ready("img", lock, tmp_path, 1 << 60)
    lock.path.write_text(json.dumps({"pid": 1, "host": "ci"}))
    assert "held by ci" in loop.ready("img", lock, tmp_path, 0)



@pytest.mark.parametrize("kind, held, reason", [
    ("splat", False, "this runner does only process-scan"),
    ("process-scan", True, "the machine became busy with another job"),
])
def test_a_claim_it_cannot_run_is_handed_back(setup, tmp_path, kind, held, reason):
    fake = state()
    lock = BusyLock(tmp_path / "busy.lock")
    if held:
        lock.path.write_text(json.dumps({"pid": 1, "host": "ci"}))
    with FakeServer(fake) as server:
        instance = loop.make([f"{server.url}={key_file(tmp_path, 'k')}"])[0]
        claim = {**fake.claim(), "kind": kind}
        assert loop.run_claim(instance, claim, setup, lock, threading.Event()) == "handed back"
    assert fake.fails == [{"reason": reason, "shutdown": True}]



def test_serve_goes_on_after_a_job_breaks(setup, tmp_path, monkeypatch):
    fake = state()
    fake.claims = 2
    stop = threading.Event()
    runs = []

    def flaky(self):
        runs.append(1)
        if len(runs) == 1:
            raise OSError("disk gone")
        stop.set()
        return "delivered"
    monkeypatch.setattr(loop.ScanJob, "run", flaky)
    monkeypatch.setattr(loop, "ready", lambda *args: None)
    monkeypatch.setattr(runner_instances.random, "uniform", lambda a, b: 0.0)
    with FakeServer(fake) as server:
        code = loop.serve(loop.make([f"{server.url}={key_file(tmp_path, 'k')}"]), setup,
                          BusyLock(tmp_path / "busy.lock"), stop)
    assert code == 0 and len(runs) == 2



@pytest.mark.parametrize("url, ok", [("https://blocwerk.example/", True), ("http://localhost:5000", True),
                                     ("http://blocwerk.example", False), ("ftp://x", False)])
def test_server_urls(url, ok):
    if ok:
        assert runner_api.check_server(url) == url.rstrip("/")
    else:
        with pytest.raises(ValueError):
            runner_api.check_server(url)



def test_the_key_is_never_in_an_error(tmp_path):
    error = runner_api.refusal(401, "", {})
    assert KEY not in str(error)
    with pytest.raises(ValueError):
        runner_api.Api("https://x", "secret-without-prefix")
    assert Path(runner_api.__file__).read_text(encoding="utf-8").count("self.key") == 2



def test_leftovers_of_a_cut_short_acquire_are_swept(tmp_path):
    lock = BusyLock(tmp_path / "busy.lock")
    for name in ("busy.lock.new-999999", "busy.lock.stale-999998", f"busy.lock.new-{os.getpid()}", "other.txt"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert sorted(lock.sweep()) == ["busy.lock.new-999999", "busy.lock.stale-999998"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"busy.lock.new-{os.getpid()}", "other.txt"]


def test_handing_back_on_stop_fits_in_systemds_stop_timeout(setup, monkeypatch):
    """The stop report against a server that keeps answering 503 with Retry-After: two short tries, one capped wait."""
    seen = []

    class Api:
        def fail(self, job, body, timeout):
            seen.append(timeout)
            raise runner_api.Transient("503", retry_after=600)
    waits = []
    monkeypatch.setattr(threading.Event, "wait", lambda self, seconds=None: waits.append(seconds) or False)
    job = runner_job.ScanJob(Api(), {"jobId": JOB, "captureId": SCAN}, setup, threading.Event())
    assert job.stopped() == "stopped"
    assert seen == [runner_job.STOP_REPORT] * 2 and waits == [runner_job.STOP_WAIT]
    assert runner_job.GRACE + 2 * runner_job.STOP_REPORT + runner_job.STOP_WAIT < 90
