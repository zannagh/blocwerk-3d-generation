"""The scan runner against a fake server over real HTTP: a job from claim to delivered result, resumed downloads,
failures, a job taken away, the runner stopping."""

import json
import sys
import threading
from pathlib import Path

import pytest

from fake_runner_server import JOB, KEY, FakeServer, State
from scanpipe.scanrunner import api as runner_api, job as runner_job, loop, transfer
from scanpipe.scanrunner.busy import BusyLock

SCAN = "E5FC2C2F-DAFC-4EE1-A862-600F533CC3F7"
STUB = '''
import json, os, signal, sys, time
from pathlib import Path
work = Path(sys.argv[sys.argv.index("--work") + 1])
mode = os.environ.get("STUB_MODE", "ok")
def status(**doc):
    (work / "status.json").write_text(json.dumps(doc))
status(state="running", stage="ortho", index=7, count=12)
signal.signal(signal.SIGTERM, lambda *a: (status(state="failed", reason="stopped", retryable=True), sys.exit(1)))
time.sleep(float(os.environ.get("STUB_SLEEP", "0.3")))
if mode == "ok":
    (work / "result.zip").write_bytes(b"the result zip")
    status(state="succeeded")
    sys.exit(0)
status(state="failed", reason="place: refused, size off by 3 %", retryable=False)
sys.exit(1)
'''


def state(**scan) -> State:
    files = {"manifest.json": json.dumps({"scanId": SCAN}).encode(), "video/seg0-000.mov": bytes(range(256)) * 400,
             "photos/p 01.heic": b"photo", **scan}
    return State({"job.json": b'{"schema": "blocwerk-scan-job/1"}', "model.json": b"{}"}, files, SCAN)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB, encoding="utf-8")
    monkeypatch.setattr(runner_job, "POLL", 0.05)
    monkeypatch.setattr(transfer.random, "uniform", lambda a, b: 0.0)  # no back-off waits
    settings = runner_job.Settings(root=tmp_path / "jobs", colmap_image="img", heartbeat=0.1,
                                   pipeline=(sys.executable, str(stub)))
    return settings


def run_job(server_state: State, settings, stop=None):
    with FakeServer(server_state) as server:
        api = runner_api.Api(server.url, KEY)
        claim = api.claim({})
        return runner_job.ScanJob(api, claim, settings, stop or threading.Event()).run()


def test_a_job_from_claim_to_delivered_result(setup):
    fake = state()
    assert run_job(fake, setup) == "delivered"
    assert fake.results == [b"the result zip"]
    assert fake.fails == []
    assert {p["stage"] for p in fake.progress} >= {"download", "ortho"}
    ortho = next(p for p in fake.progress if p["stage"] == "ortho")
    assert ortho["fraction"] == pytest.approx(7 / 12) and ortho["detail"] == "stage 7 of 12"
    assert not (setup.root / f"scan-{SCAN.lower()}").exists()  # removed once delivered
    assert ("GET", f"/api/runners/jobs/{JOB}/scan/files/photos/p%2001.heic") in fake.calls


def test_files_arrive_whole_after_a_cut_connection(setup, monkeypatch):
    fake = state()
    fake.cut["video/seg0-000.mov"] = 40000
    seen = {}
    real = runner_job.pipeline

    def look(settings, work, halt):
        seen["video"] = (work / "scan" / "video" / "seg0-000.mov").read_bytes()
        seen["bundle"] = sorted(p.name for p in (work / "bundle").iterdir())
        return real(settings, work, halt)
    monkeypatch.setattr(runner_job, "pipeline", look)
    assert run_job(fake, setup) == "delivered"
    assert seen == {"video": bytes(range(256)) * 400, "bundle": ["job.json", "model.json"]}
    assert [r for r in fake.ranges if r[0] == "video/seg0-000.mov"] == [("video/seg0-000.mov", 0),
                                                                          ("video/seg0-000.mov", 40000)]


def test_a_file_that_does_not_match_its_hash_is_fetched_again(setup):
    fake = state()
    fake.corrupt["photos/p 01.heic"] = b"other"  # same size, other bytes
    assert run_job(fake, setup) == "delivered"
    assert [c for c in fake.calls if c[1].endswith("p%2001.heic")] == [("GET", f"/api/runners/jobs/{JOB}/scan/files/"
                                                                           "photos/p%2001.heic")] * 2


def test_a_failed_pipeline_fails_the_job_with_its_reason(setup, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "fail")
    fake = state()
    assert run_job(fake, setup) == "failed"
    assert fake.fails == [{"reason": "place: refused, size off by 3 %", "retryable": False}]
    assert fake.results == []
    assert (setup.root / f"scan-{SCAN.lower()}" / "scan" / "manifest.json").exists()  # kept for a retry


def test_a_job_taken_away_stops_the_pipeline_and_reports_nothing(setup, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "30")
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/progress"] = [200] * 3 + [410]
    assert run_job(fake, setup) == "lost"
    assert fake.fails == [] and fake.results == []


def test_a_stopping_runner_hands_the_job_back(setup, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "30")
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    fake = state()
    assert run_job(fake, setup, stop) == "stopped"
    assert fake.fails == [{"reason": "the runner is stopping", "shutdown": True, "checkpointStep": 0}]


def test_a_refused_result_is_not_sent_again(setup):
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/result"] = [422]
    assert run_job(fake, setup) == "rejected"
    assert fake.fails[0]["retryable"] is False and "refused the result" in fake.fails[0]["reason"]


def test_an_upload_that_meets_a_busy_server_is_sent_again(setup):
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/result"] = [503, 429]
    assert run_job(fake, setup) == "delivered"
    assert fake.results == [b"the result zip"]


def test_a_bundle_with_other_files_is_refused(setup):
    fake = state()
    fake.bundle = __import__("fake_runner_server").zipped({"job.json": b"{}", "model.json": b"{}", "x.sh": b""})
    assert run_job(fake, setup) == "failed"
    assert fake.fails[0]["retryable"] is False and "x.sh" in fake.fails[0]["reason"]


def key_file(tmp_path, name, key=KEY):
    path = tmp_path / f"{name}.key"
    path.write_text(key + "\n", encoding="utf-8")
    return path


def serve(servers, tmp_path, setup, monkeypatch, stop, keys=None, once=False):
    """serve() over the fake servers; the lock holder seen by every job is recorded in `held`."""
    lock = BusyLock(tmp_path / "busy.lock")
    held = []
    monkeypatch.setattr(loop, "ready", lambda image, lock: None)
    real = runner_job.ScanJob.run
    monkeypatch.setattr(loop.ScanJob, "run", lambda self: (held.append((lock.holder()["job"], self.work)),
                                                           real(self))[1])
    specs = [f"{s.url}={key_file(tmp_path, str(i), (keys or {}).get(i, KEY))}" for i, s in enumerate(servers)]
    code = loop.serve(loop.make(specs), setup, lock, stop, once=once)
    return code, held, lock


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
        monkeypatch.setattr(runner_job.shutil, "rmtree", lambda *x, **k: None)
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
    found = loop.make([f"https://blocwerk.app={good}", f"https://experimental.blocwerk.app/={good}"])
    assert [i.name for i in found] == ["blocwerk.app", "experimental.blocwerk.app"]
    assert KEY not in repr(found)
    with pytest.raises(ValueError, match="twice"):
        loop.make([f"https://blocwerk.app={good}", f"https://blocwerk.app/={good}"])
    with pytest.raises(ValueError, match="no runner key"):
        loop.make([f"https://blocwerk.app={key_file(tmp_path, 'bad', 'nope')}"])
    with pytest.raises(ValueError, match="URL=KEYFILE"):
        loop.make(["https://blocwerk.app"])
    assert loop.run(["--instance", "https://blocwerk.app", "--work-root", str(tmp_path), "--colmap-image", "i"]) == 2


def test_the_busy_lock(tmp_path):
    lock = BusyLock(tmp_path / "busy.lock")
    lock.acquire("job-1")
    assert lock.holder()["job"] == "job-1" and not lock.stale()
    with pytest.raises(FileExistsError):
        BusyLock(lock.path).acquire("job-2")
    lock.release()
    assert not lock.path.exists()
    lock.path.write_text(json.dumps({"pid": 999999, "host": __import__("socket").gethostname()}))
    assert lock.stale()  # its process is gone (the PC was switched off)
    lock.acquire("job-3")
    assert lock.holder()["job"] == "job-3"
    lock.path.write_text(json.dumps({"pid": 1, "host": "other-machine"}))
    assert not lock.stale() and loop.ready.__name__ == "ready"


def test_ready_says_why_not(tmp_path, monkeypatch):
    lock = BusyLock(tmp_path / "busy.lock")
    monkeypatch.setattr(loop, "check_image", lambda image: (_ for _ in ()).throw(SystemExit("[colmap] no docker")))
    assert loop.ready("img", lock) == "[colmap] no docker"
    monkeypatch.setattr(loop, "check_image", lambda image: "docker")
    assert loop.ready("img", lock) is None
    lock.path.write_text(json.dumps({"pid": 1, "host": "ci"}))
    assert "held by ci" in loop.ready("img", lock)


@pytest.mark.parametrize("url, ok", [("https://blocwerk.app/", True), ("http://localhost:5000", True),
                                     ("http://blocwerk.app", False), ("ftp://x", False)])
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


class Response:
    """A download answer: `status` 200 (whole file) or 206 (from the asked byte)."""

    def __init__(self, data: bytes, status: int):
        self.data, self.status = data, status

    def read(self, n=-1):
        block, self.data = self.data[:n], self.data[n:]
        return block

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class Api:
    def __init__(self, data: bytes, honour_range: bool):
        self.data, self.honour, self.asked = data, honour_range, []

    def request(self, method, path, headers=None):
        start = int(headers["Range"][6:-1]) if headers and "Range" in headers else 0
        self.asked.append(start)
        return Response(self.data[start:], 206) if start and self.honour else Response(self.data, 200)


@pytest.mark.parametrize("honour", [True, False])
def test_a_part_goes_on_or_starts_over_as_the_server_answers(tmp_path, honour):
    from fake_runner_server import sha
    data = bytes(range(256)) * 10
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(data[:1000])
    api = Api(data, honour)
    assert transfer.download.fetch(api, "/x", dest, len(data), sha(data))
    assert dest.read_bytes() == data and api.asked == [1000]
    assert not transfer.download.fetch(api, "/x", dest, len(data), sha(data))  # whole: not fetched again
    assert api.asked == [1000]
