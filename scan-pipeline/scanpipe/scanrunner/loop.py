"""scan-runner: takes process-scan jobs from one or more Blocwerk instances and runs them on this machine, one at a
time across all of them.

  scan-runner --instance https://blocwerk.app=~/.config/scan-runner/prod.key \\
              --instance https://experimental.blocwerk.app=~/.config/scan-runner/exp.key \\
              --work-root ~/scan-jobs --colmap-image colmap/colmap:20261109.9263 \\
              [--busy-lock /mnt/c/BlocwerkScans/busy.lock] [--once]

Each instance has its own runner key, read from its file and never printed. The instances are asked in turn; one that
is down waits on its own back-off, one that refuses its key is dropped (exit code 3 once all are). Before each claim the
runner checks that Docker answers and the image is there, and that no other process holds the busy lock; the lock is
held while any job runs, so the machine runs one scan at a time. SIGTERM or Ctrl-C hands a running job back (it goes on
from its last finished stage next time).
"""

import argparse
import dataclasses
import logging
import platform
import signal
import sys
import threading
from importlib import metadata
from pathlib import Path

from ..docker_runner import check_image
from .busy import BusyLock
from .errors import Gone, Rejected, Transient
from .instances import Instance, Rotation, make
from .job import ScanJob, Settings

log = logging.getLogger("scan-runner")
CAPABILITY = "process-scan"
IDLE = 60.0  # seconds between checks while the machine is not ready


def parse(argv):
    p = argparse.ArgumentParser(prog="scan-runner", description=__doc__.splitlines()[0])
    p.add_argument("--instance", action="append", required=True, metavar="URL=KEYFILE",
                   help="a Blocwerk instance and the file holding this runner's key there (repeat for more)")
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--colmap-image", required=True)
    p.add_argument("--busy-lock", type=Path, default=Path("/mnt/c/BlocwerkScans/busy.lock"))
    p.add_argument("--once", action="store_true", help="stop after one job")
    return p.parse_args(argv)


def hello_body() -> dict:
    try:
        version = metadata.version("scanpipe")
    except metadata.PackageNotFoundError:
        version = "0"
    return {"runnerVersion": f"scan-runner {version}", "platform": f"{platform.system()} {platform.machine()}",
            "capabilities": [CAPABILITY], "paused": False}


def ready(image: str, lock: BusyLock) -> str | None:
    """Why this machine cannot take a job now, or None."""
    try:
        check_image(image)
    except SystemExit as error:
        return str(error)
    holder = lock.holder()
    if holder and not lock.stale():
        return f"the busy lock is held by {holder.get('host')} pid {holder.get('pid')}"
    return None


def run_claim(instance: Instance, claim: dict, settings: Settings, lock: BusyLock, stop) -> str:
    """One claimed job under the busy lock, in the instance's own work root (scan ids are per instance)."""
    if claim.get("kind") != CAPABILITY:
        instance.api.fail(claim["jobId"], {"reason": f"this runner does only {CAPABILITY}", "retryable": True})
        return "handed back"
    lock.acquire(f"{instance.name}/{claim['jobId']}")
    with lock:
        own = dataclasses.replace(settings, root=settings.root / instance.name)
        return ScanJob(instance.api, claim, own, stop).run()


def serve(instances: list[Instance], settings: Settings, lock: BusyLock, stop, once: bool = False) -> int:
    """Asks the instances in turn and runs their jobs until `stop` (or one job with `once`). Exit code: 0, or 3
    when every instance refused its key."""
    rotation = Rotation(instances, hello_body())
    while not stop.is_set():
        if not rotation.live():
            return 3
        reason = ready(settings.colmap_image, lock)
        if reason:
            log.warning("not taking jobs: %s", reason)
            stop.wait(IDLE)
            continue
        instance = rotation.next()
        if instance is None:
            stop.wait(rotation.wait_hint())
            continue
        claim = rotation.claim(instance, {"maxBundleBytes": 64 << 20})
        if not claim:
            continue
        try:
            outcome = run_claim(instance, claim, settings, lock, stop)
        except (Transient, Gone, Rejected, FileExistsError) as error:  # the lease runs out; the job comes back
            rotation.failed(instance, error)
            continue
        log.info("%s job %s: %s", instance.name, claim["jobId"], outcome)
        if once:
            return 0
    return 0


def run(argv=None) -> int:
    args = parse(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        instances = make(args.instance)
    except (ValueError, OSError) as error:
        log.error("%s", error)
        return 2
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    settings = Settings(root=args.work_root.expanduser().resolve(), colmap_image=args.colmap_image)
    return serve(instances, settings, BusyLock(args.busy_lock), stop, args.once)


def main():
    sys.exit(run())
