"""The busy lock (C:\\scan-work\\busy.lock on the GPU host): there while the runner holds a job, so the machine's idle
power-off waits. It names the process by host, boot and start time as well as its pid: after a reboot a new process
may get the same pid (even this runner's own), so a lock from another boot, or whose pid now belongs to a process that
started at another time, is stale and this runner's to take over."""

import json
import os
import socket
import time
from pathlib import Path

BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def boot_id() -> str | None:
    try:
        return BOOT_ID.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def start_time(pid: int) -> str | None:
    """When the process started (clock ticks since boot, /proc/<pid>/stat field 22); None where there is no /proc or
    no such process."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OverflowError:
        return False
    return True


def me() -> dict:
    pid = os.getpid()
    return {"pid": pid, "host": socket.gethostname(), "boot": boot_id(), "started": start_time(pid)}


def stale_doc(doc: dict | None) -> bool:
    """A lock of this machine whose process is gone: another boot, a dead pid, or a pid that started at another time."""
    if not isinstance(doc, dict):
        return True  # cannot be read: a cut-off write
    if doc.get("host") != socket.gethostname():
        return False
    if doc.get("boot") and boot_id() and doc["boot"] != boot_id():
        return True
    pid = doc.get("pid")
    if not isinstance(pid, int) or not alive(pid):
        return True
    return bool(doc.get("started")) and start_time(pid) not in (None, doc["started"])


def read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class BusyLock:
    def __init__(self, path: Path):
        self.path = path

    def holder(self) -> dict | None:
        return read(self.path)

    def held(self) -> bool:
        """Another live process holds it."""
        return self.path.exists() and not stale_doc(self.holder())

    def take_over(self):
        """Moves a stale lock aside in one step; when two runners race, only one moves it, and a lock that turned
        out to be live by then is put back."""
        aside = self.path.with_name(f"{self.path.name}.stale-{os.getpid()}")
        try:
            os.rename(self.path, aside)
        except FileNotFoundError:
            return
        if stale_doc(read(aside)):
            aside.unlink(missing_ok=True)
            return
        try:
            os.link(aside, self.path)  # a live lock after all: back, unless someone holds the name already
        except FileExistsError:
            pass
        aside.unlink(missing_ok=True)

    def acquire(self, job: str):
        """Takes the lock for `job`; raises FileExistsError while another live process holds it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and stale_doc(self.holder()):
            self.take_over()
        doc = json.dumps({**me(), "job": job, "since": time.time()})
        whole = self.path.with_name(f"{self.path.name}.new-{os.getpid()}")
        whole.write_text(doc, encoding="utf-8")
        try:
            os.link(whole, self.path)  # the lock appears whole or not at all; FileExistsError when held
        except FileExistsError:
            raise
        except OSError:  # a file system without hard links: exclusive create, then write
            handle = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(doc)
        finally:
            whole.unlink(missing_ok=True)

    def sweep(self) -> list[str]:
        """Removes what an acquire or a takeover cut short left next to the lock (`.new-<pid>`, `.stale-<pid>`),
        unless that process still runs (it may be in the middle of one)."""
        gone = []
        for kind in ("new", "stale"):
            for left in self.path.parent.glob(f"{self.path.name}.{kind}-*"):
                pid = left.name.rsplit("-", 1)[1]
                if not pid.isdigit() or not alive(int(pid)):
                    left.unlink(missing_ok=True)
                    gone.append(left.name)
        return gone

    def release(self):
        doc = self.holder()
        mine = me()
        if doc and all(doc.get(k) == mine[k] for k in ("pid", "host", "boot", "started")):
            self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
