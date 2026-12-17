"""The pipeline version a result names: `scan-process <version> (<commit>)`."""

import os
import subprocess
from importlib import metadata
from pathlib import Path


def commit() -> str:
    """SCANPIPE_COMMIT when set (an install without git), else the checkout's commit, `-dirty` with local changes."""
    if os.environ.get("SCANPIPE_COMMIT"):
        return os.environ["SCANPIPE_COMMIT"]
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, stdin=subprocess.DEVNULL).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", ".."], capture_output=True,
                               text=True, check=True, stdin=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def describe() -> str:
    try:
        number = metadata.version("scanpipe")
    except metadata.PackageNotFoundError:
        number = "0"
    return f"scan-process {number} ({commit()})"
