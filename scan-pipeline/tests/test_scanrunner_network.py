"""A network that goes away (no route, TLS, network down) while the scan runner talks to its server."""

import errno
import ssl
import threading

import pytest

from fake_runner_server import FakeServer
from runner_fixture import serve, setup, state
from scanpipe.scanrunner import api as runner_api, download

LOSSES = [OSError(errno.EHOSTUNREACH, "No route to host"), OSError(errno.ENETDOWN, "Network is down"),
          ssl.SSLError("record layer failure"), ssl.SSLEOFError("EOF occurred")]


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
