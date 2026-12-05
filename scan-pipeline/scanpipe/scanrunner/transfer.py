"""What a scan job moves: the job bundle and the scan's files down (each resumable and checked), the result zip up.
Every transfer is retried on network trouble with back-off until the job is stopped or taken away."""

import logging
import random
import zipfile
from pathlib import Path
from urllib.parse import quote

from ..job import format as fmt
from . import download
from .api import NETWORK
from .errors import Stopped, Transient

log = logging.getLogger("scan-runner")
TRIES = 8
BUNDLE_NAMES = ("job.json", "model.json")


class Progress:
    """What the heartbeat reports: the stage and how far, as the transfers and the pipeline update it."""

    def __init__(self):
        self.stage, self.fraction, self.detail = "download", 0.0, None

    def body(self) -> dict:
        return {"stage": self.stage, "fraction": round(min(max(self.fraction, 0.0), 1.0), 3), "detail": self.detail}


def retried(action, what: str, stop, tries: int = TRIES):
    """Runs `action()` until it succeeds; Transient waits with back-off (or Retry-After) and tries again."""
    for attempt in range(tries):
        if stop.is_set():
            raise Stopped(f"{what}: stopped")
        try:
            return action()
        except Transient as error:
            delay = max(error.retry_after or 0, min(60.0, 2 ** attempt) * random.uniform(0.8, 1.2))
            log.warning("%s: %s; again in %.0f s", what, error, delay)
            if stop.wait(delay):
                raise Stopped(f"{what}: stopped") from error
    raise Transient(f"{what}: gave up after {tries} tries")


def unpack_bundle(archive: Path, target: Path):
    """job.json and model.json, nothing else, as plain files."""
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = [n for n in bundle.namelist() if not n.endswith("/")]
        if sorted(names) != sorted(BUNDLE_NAMES):
            raise fmt.JobError(f"the job bundle holds {names}, not {list(BUNDLE_NAMES)}")
        for name in BUNDLE_NAMES:
            (target / name).write_bytes(bundle.read(name))


def bundle(api, claim: dict, work: Path, stop) -> Path:
    """Downloads and unpacks this job's bundle; returns the folder with job.json and model.json."""
    job_id = claim["jobId"]
    archive = work / "bundles" / f"{job_id}.zip"
    retried(lambda: download.fetch(api, f"/api/runners/jobs/{job_id}/bundle", archive, claim["bundleBytes"],
                                   claim["bundleSha256"], stop), "bundle", stop)
    unpack_bundle(archive, work / "bundle")
    return work / "bundle"


def scan_files(api, job_id: str, scan: Path, progress: Progress, stop):
    """manifest.json and every file of the scan into `scan`; files there already and whole are skipped."""
    listing = retried(lambda: api.scan_files(job_id), "scan listing", stop)
    files = [(f"/api/runners/jobs/{job_id}/scan/manifest", "manifest.json", listing["manifestBytes"],
              listing["manifestSha256"])]
    for entry in listing["files"]:
        name = fmt.safe_relative(entry["name"], "scan file")
        files.append((f"/api/runners/jobs/{job_id}/scan/files/{quote(name, safe='/')}", name,
                      entry["bytes"], entry["sha256"]))
    total, done = sum(f[2] for f in files) or 1, 0
    for index, (path, name, size, digest) in enumerate(files, 1):
        progress.detail = f"scan file {index} of {len(files)}"
        retried(lambda: download.fetch(api, path, scan / name, size, digest, stop), name, stop)
        done += size
        progress.fraction = done / total
    return len(files)


def upload(api, job_id: str, archive: Path, progress: Progress, stop):
    """PUTs the result zip; answers 2xx or raises (Rejected, Gone, Transient after the tries)."""
    size = archive.stat().st_size
    progress.stage, progress.fraction, progress.detail = "upload", 0.0, f"{size >> 20} MB"

    def send():
        try:
            with open(archive, "rb") as body:
                with api.request("PUT", f"/api/runners/jobs/{job_id}/result", body,
                                 {"Content-Type": "application/zip"}, timeout=600, length=size) as response:
                    response.read()
        except NETWORK as error:
            raise Transient(f"upload: connection lost ({error})") from None
        progress.fraction = 1.0
    retried(send, "upload", stop)
