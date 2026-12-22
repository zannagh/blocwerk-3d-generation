"""Scans that stay on this machine after their job: a failed job that may be tried again, or one handed back, keeps its
work folder, and another runner may finish the job. Such a folder goes once nothing in it changed for `keep` seconds,
so a scan (pictures of somebody's home) never stays here without limit. The server still has the scan; a job that comes
back later downloads it again."""

import logging
import shutil
import time
from pathlib import Path

log = logging.getLogger("scan-runner")
KEEP = 3 * 86400.0  # seconds
EVERY = 3600.0  # seconds between two looks


def last_change(folder: Path) -> float:
    """The newest modification time in the folder; a file that goes while it is read does not count."""
    newest = folder.lstat().st_mtime
    for path in folder.rglob("*"):
        try:
            newest = max(newest, path.lstat().st_mtime)
        except FileNotFoundError:
            pass
    return newest


def sweep(root: Path, keep: float = KEEP, now: float | None = None) -> list[str]:
    """Removes the work folders (`<root>/<instance>/scan-*`) unused for `keep` seconds; their names. Nothing else under
    the root is touched, no link is followed. Only while this machine runs no job."""
    now = time.time() if now is None else now
    gone = []
    for folder in sorted(root.glob("*/scan-*")):
        if folder.is_symlink() or folder.parent.is_symlink() or not folder.is_dir():
            continue
        try:
            if now - last_change(folder) < keep:
                continue
            shutil.rmtree(folder)
        except OSError as error:
            log.warning("could not remove the old work folder %s: %s", folder.name, error)
            continue
        log.info("removed the work folder %s: unused for %.0f days", folder.name, keep / 86400)
        gone.append(folder.name)
    return gone


class Sweeper:
    """`sweep` at the first call and then at most once an hour."""

    def __init__(self, root: Path, keep: float):
        self.root, self.keep, self.next = root, keep, 0.0

    def run(self):
        if time.monotonic() >= self.next:
            self.next = time.monotonic() + EVERY
            sweep(self.root, self.keep)
