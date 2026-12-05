"""The busy lock (C:\\BlocwerkScans\\busy.lock on the PC): there while the runner holds a job, so the machine's idle
power-off waits. It names the process and job; a lock left by a process that is gone (the PC was switched off) is
this runner's to take over."""

import json
import os
import socket
import time
from pathlib import Path


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class BusyLock:
    def __init__(self, path: Path):
        self.path = path

    def holder(self) -> dict | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def stale(self) -> bool:
        """A lock of this machine whose process is gone, or one that cannot be read."""
        doc = self.holder()
        if doc is None:
            return self.path.exists()
        return doc.get("host") == socket.gethostname() and not alive(int(doc.get("pid", 0)))

    def acquire(self, job_id: str):
        """Takes the lock for `job_id`; raises FileExistsError while another live process holds it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.stale():
            self.path.unlink(missing_ok=True)
        doc = {"pid": os.getpid(), "host": socket.gethostname(), "job": job_id, "since": time.time()}
        handle = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(doc, stream)

    def release(self):
        doc = self.holder()
        if doc and doc.get("pid") == os.getpid() and doc.get("host") == socket.gethostname():
            self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
