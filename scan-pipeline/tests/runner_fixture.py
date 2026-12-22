"""Shared pieces of the scan runner tests: a scan on the fake server, a stand-in pipeline, serve() over fake
servers."""

import json
import sys
import threading

import pytest

from fake_runner_server import FakeServer, KEY, State
from scanpipe.scanrunner import api as runner_api, job as runner_job, leftovers, loop, transfer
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
if mode == "retry":
    status(state="failed", reason="ortho: out of memory", retryable=True)
    sys.exit(1)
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
    monkeypatch.setattr(leftovers, "remove_volumes", lambda out: [])  # never this machine's Docker
    settings = runner_job.Settings(root=tmp_path / "jobs", colmap_image="img", heartbeat=0.1,
                                   pipeline=(sys.executable, str(stub)))
    return settings


def run_job(server_state: State, settings, stop=None):
    with FakeServer(server_state) as server:
        api = runner_api.Api(server.url, KEY)
        claim = api.claim({})
        return runner_job.ScanJob(api, claim, settings, stop or threading.Event()).run()


def key_file(tmp_path, name, key=KEY):
    path = tmp_path / f"{name}.key"
    path.write_text(key + "\n", encoding="utf-8")
    return path


def serve(servers, tmp_path, setup, monkeypatch, stop, keys=None, once=False):
    """serve() over the fake servers; the lock holder seen by every job is recorded in `held`."""
    lock = BusyLock(tmp_path / "busy.lock")
    held = []
    monkeypatch.setattr(loop, "ready", lambda *args: None)
    real = runner_job.ScanJob.run
    monkeypatch.setattr(loop.ScanJob, "run", lambda self: (held.append((lock.holder()["job"], self.work)),
                                                           real(self))[1])
    specs = [f"{s.url}={key_file(tmp_path, str(i), (keys or {}).get(i, KEY))}" for i, s in enumerate(servers)]
    code = loop.serve(loop.make(specs), setup, lock, stop, once=once)
    return code, held, lock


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

