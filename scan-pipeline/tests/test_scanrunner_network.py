"""A network that goes away (no route, TLS, network down) while the scan runner talks to its server, or something on
the way (a proxy, a sign-in page) that answers in its place."""

import errno
import ssl
import threading

import pytest

from fake_runner_server import JOB, FakeServer
from runner_fixture import SCAN, run_job, serve, setup, state
from scanpipe.scanrunner import api as runner_api, download, transfer

LOSSES = [OSError(errno.EHOSTUNREACH, "No route to host"), OSError(errno.ENETDOWN, "Network is down"),
          ssl.SSLError("record layer failure"), ssl.SSLEOFError("EOF occurred")]
PAGE = b"<!doctype html><title>Back soon</title>"
NOT_THE_SERVERS = {"page": PAGE, "nothing": b"", "foreign": b'{"message": "maintenance"}'}
JOB_PATH = f"/api/runners/jobs/{JOB}"


class Broken:
    """An open answer whose connection is gone when it is read."""

    status = 200

    def __init__(self, error):
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, *_):
        raise self.error


@pytest.mark.parametrize("path", ["/api/runners/hello", "/api/runners/claim"])
@pytest.mark.parametrize("while_reading", [True, False])
@pytest.mark.parametrize("error", LOSSES, ids=lambda e: type(e).__name__ + str(e.errno or ""))
def test_a_lost_network_does_not_end_the_runner(setup, tmp_path, monkeypatch, path, while_reading, error):
    fake, losses, real = state(), [error], runner_api.OPENER.open

    def flaky(request, timeout=None):
        if losses and request.full_url.endswith(path):
            lost = losses.pop()
            if while_reading:
                return Broken(lost)
            raise lost
        return real(request, timeout=timeout)
    monkeypatch.setattr(runner_api.OPENER, "open", flaky)
    with FakeServer(fake) as server:
        code, _, _ = serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert code == 0 and not losses and fake.results


def test_a_download_calls_a_lost_network_transient_and_a_full_disk_not(tmp_path, monkeypatch):
    part = tmp_path / "video.mov.part"
    with pytest.raises(runner_api.Transient, match="video.mov: connection lost"):
        download.receive(Broken(LOSSES[0]), part, append=False, stop=None)

    class Full:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def write(self, _):
            raise OSError(errno.ENOSPC, "No space left on device")

    class Fine(Broken):
        def read(self, *_):
            return b"bytes"
    monkeypatch.setattr(download, "open", lambda *_: Full(), raising=False)
    with pytest.raises(OSError, match="No space left"):
        download.receive(Fine(None), part, append=False, stop=None)


@pytest.mark.parametrize("path", ["/api/runners/hello", "/api/runners/claim"])
@pytest.mark.parametrize("body", [PAGE, b"\xff\xfe", b"[]", b'"ok"'], ids=["page", "bytes", "list", "text"])
def test_an_answer_that_is_not_the_servers_does_not_end_the_runner(setup, tmp_path, monkeypatch, path, body):
    fake = state()
    fake.pages[path] = [body]
    with FakeServer(fake) as server:
        code, _, _ = serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert code == 0 and not fake.pages[path] and fake.results


@pytest.mark.parametrize("call", ["scan", "result"])
@pytest.mark.parametrize("body", NOT_THE_SERVERS.values(), ids=NOT_THE_SERVERS)
def test_a_job_goes_on_after_an_answer_that_is_not_the_servers(setup, call, body):
    fake = state()
    fake.pages[f"{JOB_PATH}/{call}"] = [body] * 2
    assert run_job(fake, setup) == "delivered"
    assert fake.results == [b"the result zip"] and fake.fails == []


@pytest.mark.parametrize("body", NOT_THE_SERVERS.values(), ids=NOT_THE_SERVERS)
def test_a_result_the_server_did_not_take_is_not_delivered(setup, body):
    fake = state()
    fake.pages[f"{JOB_PATH}/result"] = [body] * transfer.TRIES
    assert run_job(fake, setup) == "failed"
    assert fake.results == [] and fake.fails == [{"reason": "upload: gave up after 8 tries", "unreachable": True}]
    assert (setup.root / f"scan-{SCAN.lower()}" / "result.zip").exists()  # hours of work: the next try goes on from there


def test_the_end_of_a_job_is_reported_again_after_a_page(setup, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "retry")
    fake = state()
    fake.pages[f"{JOB_PATH}/fail"] = [PAGE]
    assert run_job(fake, setup) == "failed"
    assert fake.fails == [{"reason": "ortho: out of memory", "retryable": True}]
