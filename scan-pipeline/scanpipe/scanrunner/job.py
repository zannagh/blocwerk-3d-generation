"""One claimed process-scan job: bundle and scan files down, `scan-job run` as a child process, the result up.

The work folder is per scan (`<root>/scan-<scan id>`), so a job that comes back after the PC was off, or a new job
for the same scan, finds its files and finished stages. It is removed once the server took the result.
"""

import logging
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..job import format as fmt
from . import transfer
from .errors import Gone, Rejected, Stopped, Transient, Unauthorized
from .heartbeat import Heartbeat

log = logging.getLogger("scan-runner")
POLL = 5.0
GRACE = 120  # seconds the pipeline gets after SIGTERM to note where it stopped


@dataclass
class Settings:
    root: Path  # work folders live here
    colmap_image: str
    heartbeat: float = 30.0
    pipeline: tuple = (sys.executable, "-m", "scanpipe.job.cli")  # scan-job


class Either:
    """Set when any of its events is: the runner stops, or the server took the job away."""

    def __init__(self, *events):
        self.events = events

    def is_set(self) -> bool:
        return any(event.is_set() for event in self.events)

    def wait(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while not self.is_set() and time.monotonic() < end:
            self.events[0].wait(min(1.0, max(0.0, end - time.monotonic())))
        return self.is_set()


def work_folder(root: Path, claim: dict) -> Path:
    key = (claim.get("captureId") or claim["jobId"]).lower()
    fmt.safe_relative(key, "scan id")
    return root / f"scan-{key}"


def describe(progress: transfer.Progress, work: Path):
    """The heartbeat's body: the transfer's, or while the pipeline runs, its status.json."""
    def body():
        status = fmt.read_status(work) if progress.stage == "pipeline" else None
        if status and status.get("state") == "running" and status.get("count"):
            return {"stage": status.get("stage"), "fraction": status.get("index", 0) / status["count"],
                    "detail": f"stage {status.get('index', 0)} of {status['count']}"}
        return progress.body()
    return body


def pipeline(settings: Settings, work: Path, halt) -> int | None:
    """Runs scan-job; its exit code, or None when it was stopped (the runner stops or the job was taken away)."""
    command = [*settings.pipeline, "run", "--bundle", str(work / "bundle"), "--scan",
               str(work / "scan"), "--work", str(work), "--colmap-image", settings.colmap_image]
    with open(work / "pipeline.log", "a", encoding="utf-8") as log_file:
        child = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while child.poll() is None:
            if halt.is_set():
                child.terminate()  # scan-job notes the stop in status.json; finished stages stay
                try:
                    child.wait(GRACE)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                return None
            halt.wait(POLL)
    return child.returncode


def failure(work: Path, code: int) -> dict:
    """The fail body for a pipeline that ended without a result."""
    status = fmt.read_status(work) or {}
    if code == 1 and status.get("state") == "failed":
        return {"reason": status.get("reason") or "the pipeline failed", "retryable": bool(status.get("retryable"))}
    return {"reason": f"the pipeline stopped with exit code {code}", "retryable": True}


def finished_stages(work: Path) -> int:
    return len(list((work / "out" / ".done").glob("*.json")))


class ScanJob:
    def __init__(self, api, claim: dict, settings: Settings, stop):
        self.api, self.claim, self.settings, self.stop = api, claim, settings, stop
        self.job_id = claim["jobId"]
        self.work = work_folder(settings.root, claim)
        self.progress = transfer.Progress()

    def run(self) -> str:
        """Does the job; returns what became of it: delivered, failed, rejected, stopped or lost."""
        self.work.mkdir(parents=True, exist_ok=True)
        interval = min(self.settings.heartbeat, max(5.0, self.claim.get("leaseSeconds", 300) / 3))
        with Heartbeat(self.api, self.job_id, describe(self.progress, self.work), interval) as beat:
            try:
                return self.steps(beat)
            except (Gone, Unauthorized):
                return "lost"
            except Stopped:
                return self.stopped(beat)
            except (fmt.JobError, Transient) as error:
                return self.give_up(str(error), retryable=isinstance(error, Transient))

    def steps(self, beat) -> str:
        halt = Either(self.stop, beat.lost)
        transfer.bundle(self.api, self.claim, self.work, halt)
        transfer.scan_files(self.api, self.job_id, self.work / "scan", self.progress, halt)
        self.progress.stage, self.progress.detail = "pipeline", None
        code = pipeline(self.settings, self.work, halt)
        if code is None:
            raise Stopped("pipeline stopped")
        if code != 0:
            body = failure(self.work, code)
            return self.give_up(body["reason"], body["retryable"])
        try:
            transfer.upload(self.api, self.job_id, self.work / fmt.RESULT_ZIP, self.progress, halt)
        except Rejected as error:
            return self.give_up(f"the server refused the result: {error}", retryable=False, outcome="rejected")
        shutil.rmtree(self.work, ignore_errors=True)
        return "delivered"

    def stopped(self, beat) -> str:
        if beat.lost.is_set():
            return "lost"
        self.send_fail({"reason": "the runner is stopping", "shutdown": True,
                        "checkpointStep": finished_stages(self.work)})
        return "stopped"

    def give_up(self, reason: str, retryable: bool, outcome: str = "failed") -> str:
        log.error("job %s failed: %s", self.job_id, reason)
        self.send_fail({"reason": reason[:1000], "retryable": retryable})
        return outcome

    def send_fail(self, body: dict):
        try:
            transfer.retried(lambda: self.api.fail(self.job_id, body), "fail", threading.Event(), tries=3)
        except (Gone, Unauthorized, Rejected, Transient) as error:
            log.warning("could not report the job's end (%s); the lease runs out instead", error)
