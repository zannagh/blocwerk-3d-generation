"""Removes what a scan leaves on this machine: its work folder and its Docker volumes, both with pictures of somebody's
home.

A failed job that may be tried again, or one handed back, keeps both, so a next try goes on from the last finished
stage. They go once nothing in the folder changed for `keep` seconds AND the scan's server says that no job of the scan
is waiting or running. A server that cannot be asked (down, too old to know the question, refuses the key, no longer
one of this runner's instances) means that nothing of it is removed."""

import logging
import shutil
import time
import uuid
from pathlib import Path

from ..docker_runner import remove_volumes
from .errors import Gone, Rejected, Transient, Unauthorized

log = logging.getLogger("scan-runner")
KEEP = 3 * 86400.0  # seconds
EVERY = 3600.0  # seconds between two looks
WORK, REMOVING = "scan-", "removing-"
ASK_AT_ONCE = 100  # scan ids in one question (the server's limit)


def last_change(folder: Path) -> float:
    """The newest modification time in the folder; a file that goes while it is read does not count."""
    newest = folder.lstat().st_mtime
    for path in folder.rglob("*"):
        try:
            newest = max(newest, path.lstat().st_mtime)
        except FileNotFoundError:
            pass
    return newest


def folders(root: Path, prefix: str) -> list[Path]:
    """The real folders of that name directly under an instance's root; a link is never followed."""
    if root.is_symlink():
        return []
    return [f for f in sorted(root.glob(f"{prefix}*")) if f.is_dir() and not f.is_symlink()]


def finish(folder: Path) -> bool:
    """Empties a `removing-scan-...` folder, then removes the scan's volumes, then the folder: its name is what tells
    the volumes, so it stays until they are gone. False: not done, the next sweep goes on."""
    work = folder.with_name(folder.name.removeprefix(REMOVING))
    try:
        for child in folder.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        if not work.exists():  # else the scan came back meanwhile: the volumes are the new job's
            remove_volumes(work / "out")
        folder.rmdir()
        return True
    except (OSError, RuntimeError) as error:
        log.warning("could not remove all of %s, trying again later: %s", work.name, error)
        return False


def remove(work: Path) -> bool:
    """Removes a scan's work folder and volumes. The folder gets another name first: cut short, it must not look like
    one with finished stages."""
    folder = work.with_name(REMOVING + work.name)
    if folder.exists() and not finish(folder):
        return False
    try:
        work.rename(folder)
    except FileNotFoundError:
        return True
    except OSError as error:
        log.warning("could not remove %s, trying again later: %s", work.name, error)
        return False
    return finish(folder)


def is_id(name: str) -> bool:
    try:
        return str(uuid.UUID(name)) == name
    except ValueError:
        return False


def unwanted(api, ids: list[str]) -> set[str]:
    """Those of the scans that the server has no waiting or running job for; none when it cannot be asked."""
    done = set()
    for start in range(0, len(ids), ASK_AT_ONCE):
        asked = ids[start:start + ASK_AT_ONCE]
        try:
            waiting = api.waiting_scans(asked)
        except (Transient, Gone, Rejected, Unauthorized, ValueError) as error:
            log.warning("could not ask which scans are still needed, so none is removed: %s", error)
            return set()
        done |= set(asked) - waiting
    return done


def sweep(root: Path, api, keep: float = KEEP, now: float | None = None) -> list[str]:
    """Removes one instance's scans that are over and unused for `keep` seconds, and goes on with removals cut short;
    the names of the scans that went. Only while this machine runs no job."""
    now = time.time() if now is None else now
    for folder in folders(root, REMOVING + WORK):
        finish(folder)
    named = {f.name.removeprefix(WORK): f for f in folders(root, WORK)}
    old = {scan: f for scan, f in named.items() if is_id(scan) and now - last_change(f) >= keep}
    gone = [old[scan].name for scan in sorted(unwanted(api, sorted(old))) if remove(old[scan])]
    for name in gone:
        log.info("removed %s: over, and unused for %.0f days", name, keep / 86400)
    return gone


class Sweeper:
    """`sweep` for every instance at the first call and then at most once an hour."""

    def __init__(self, root: Path, keep: float):
        self.root, self.keep, self.next = root, keep, 0.0

    def run(self, instances):
        if time.monotonic() < self.next:
            return
        self.next = time.monotonic() + EVERY
        for instance in instances:
            try:
                sweep(self.root / instance.name, instance.api, self.keep)
            except OSError as error:  # cleaning up never ends the runner
                log.warning("%s: could not look for old scans: %s", instance.name, error)
