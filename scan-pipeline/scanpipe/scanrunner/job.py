"""One claimed process-scan job: bundle and scan files down, `scan-job run` as a child process, the result up.

The work folder is per scan (`<root>/scan-<scan id>`), so a job that comes back after the GPU host was off, or a new job
for the same scan, finds its files and finished stages. It is removed once the server took the result, when the job
is over for good (410 "over"), and when it failed in a way another try would not fix; a job only back in the queue
keeps it until the server has no job for the scan any more and it was unused for `keep` seconds. The scan's Docker
volumes go with the folder (leftovers.py).

Stopping: the runner's SIGTERM (or one sent to the whole service) stops the pipeline within GRACE seconds and hands the
job back as a shutdown, so systemd's default 90 s stop timeout (TimeoutStopSec) is enough.
"""

import logging
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from ..job import format as fmt
from . import transfer
from .either import Either
from .errors import Gone, Rejected, Stopped, Transient, Unauthorized
from .heartbeat import Heartbeat
from .leftovers import KEEP, remove

log = logging.getLogger("scan-runner")
POLL = 5.0
GRACE = 45  # seconds the pipeline gets after SIGTERM to note where it stopped and remove its containers
STOP_REPORT = 15  # seconds per try to hand the job back; GRACE + 2 tries + one wait of at most STOP_WAIT: under 90 s
STOP_WAIT = 10


@dataclass
class Settings:
    root: Path  # work folders live here
    colmap_image: str
    heartbeat: float = 30.0
    min_free: int = 60 << 30  # bytes free under root before a claim
    keep: float = KEEP  # seconds an unused work folder stays
    pipeline: tuple = (sys.executable, "-m", "scanpipe.job.cli")  # scan-job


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


def end_child(child: subprocess.Popen):
    child.terminate()  # scan-job notes the stop in status.json and removes its containers; finished stages stay
    try:
        child.wait(GRACE)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def pipeline(settings: Settings, work: Path, halt) -> int | None:
    """Runs scan-job; its exit code, or None when it was stopped (the runner stops or the job was taken away), also
    when the stop and the child's own end come together (a SIGTERM to the whole service reaches both)."""
    command = [*settings.pipeline, "run", "--bundle", str(work / "bundle"), "--scan",
               str(work / "scan"), "--work", str(work), "--colmap-image", settings.colmap_image]
    with open(work / "pipeline.log", "a", encoding="utf-8") as log_file:
        child = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while child.poll() is None and not halt.is_set():
            halt.wait(POLL)
        if child.poll() is None:
            end_child(child)
    return None if halt.is_set() else child.returncode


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
        """Does the job; returns what became of it: delivered, failed, rejected, stopped, requeued or over."""
        self.work.mkdir(parents=True, exist_ok=True)
        interval = min(self.settings.heartbeat, max(5.0, self.claim.get("leaseSeconds", 300) / 3))
        with Heartbeat(self.api, self.job_id, describe(self.progress, self.work), interval) as beat:
            try:
                return self.steps(Either(self.stop, beat.lost))
            except Gone as error:
                return self.taken(error.over)
            except Unauthorized:
                return "requeued"
            except Stopped:
                return self.taken(beat.over) if beat.lost.is_set() else self.stopped()
            except Transient as error:  # a transfer gave up: the network or the server stayed away
                return self.give_up({"reason": str(error)[:1000], "unreachable": True}, "failed")
            except fmt.JobError as error:  # what the server sent cannot be used: another try gets the same
                return self.give_up({"reason": str(error)[:1000], "retryable": False}, "failed")
            except Exception as error:  # anything else (a runner bug too) ends this job, never the runner
                log.exception("job %s broke", self.job_id)
                return self.give_up({"reason": f"runner: {error}"[:1000], "retryable": True}, "failed")

    def steps(self, halt) -> str:
        transfer.bundle(self.api, self.claim, self.work, halt)
        transfer.scan_files(self.api, self.job_id, self.work / "scan", self.progress, halt)
        self.progress.stage, self.progress.detail = "pipeline", None
        code = pipeline(self.settings, self.work, halt)
        if code is None:
            raise Stopped("pipeline stopped")
        if code != 0:
            return self.give_up(failure(self.work, code), "failed")
        try:
            transfer.upload(self.api, self.job_id, self.work / fmt.RESULT_ZIP, self.progress, halt)
        except Rejected as error:
            return self.give_up({"reason": f"the server refused the result: {error}", "retryable": False},
                                "rejected")
        self.remove_work()
        return "delivered"

    def taken(self, over: bool) -> str:
        """The server took the job away: over for good drops the work folder, back in the queue keeps it."""
        if over:
            self.remove_work()
            return "over"
        return "requeued"

    def stopped(self) -> str:
        self.send_fail({"reason": "the runner is stopping", "shutdown": True,
                        "checkpointStep": finished_stages(self.work)}, tries=2, timeout=STOP_REPORT,
                       longest=STOP_WAIT)
        return "stopped"

    def give_up(self, body: dict, outcome: str) -> str:
        log.error("job %s failed: %s", self.job_id, body.get("reason"))
        self.send_fail(body)
        if body.get("retryable") is False:  # no other try will use the files
            self.remove_work()
        return outcome

    def remove_work(self):
        remove(self.work)

    def send_fail(self, body: dict, tries: int = 3, timeout: float = 60, longest: float = 60):
        try:
            transfer.retried(lambda: self.api.fail(self.job_id, body, timeout), "fail", threading.Event(), tries,
                             longest)
        except (Gone, Unauthorized, Rejected, Transient) as error:
            log.warning("could not report the job's end (%s); the lease runs out instead", error)
