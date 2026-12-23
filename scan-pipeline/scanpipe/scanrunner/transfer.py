"""What a scan job moves: the job bundle and the scan's files down (each resumable and checked), the result zip up.
Every transfer is retried on network trouble with back-off until the job is stopped or taken away."""

import logging
import random
import zipfile
from pathlib import Path
from urllib.parse import quote

from ..job import format as fmt
from . import download
from .api import NETWORK, answer
from .errors import Stopped, Transient

log = logging.getLogger("scan-runner")
TRIES = 8
BUNDLE_NAMES = ("job.json", "model.json")  # a create job's bundle has no model.json


class Progress:
    """What the heartbeat reports: the stage and how far, as the transfers and the pipeline update it."""

    def __init__(self):
        self.stage, self.fraction, self.detail = "download", 0.0, None

    def body(self) -> dict:
        return {"stage": self.stage, "fraction": round(min(max(self.fraction, 0.0), 1.0), 3), "detail": self.detail}


def retried(action, what: str, stop, tries: int = TRIES, longest: float = 60.0):
    """Runs `action()` until it succeeds; Transient waits with back-off (or Retry-After, both at most `longest`
    seconds) and tries again; after the last try it gives up at once."""
    for attempt in range(tries):
        if stop.is_set():
            raise Stopped(f"{what}: stopped")
        try:
            return action()
        except Transient as error:
            if attempt == tries - 1:
                raise Transient(f"{what}: gave up after {tries} tries") from error
            delay = min(longest, max(error.retry_after or 0, 2 ** attempt * random.uniform(0.8, 1.2)))
            log.warning("%s: %s; again in %.0f s", what, error, delay)
            if stop.wait(delay):
                raise Stopped(f"{what}: stopped") from error
    raise Transient(f"{what}: gave up after {tries} tries")


def unpack_bundle(archive: Path, target: Path):
    """job.json and model.json (none for a create job), nothing else, as plain files."""
    target.mkdir(parents=True, exist_ok=True)
    try:
        bundle = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as error:
        raise fmt.JobError(f"the job bundle is no zip: {error}") from error
    with bundle:
        names = [n for n in bundle.namelist() if not n.endswith("/")]
        if sorted(names) not in (sorted(BUNDLE_NAMES), [fmt.JOB_FILE]):
            raise fmt.JobError(f"the job bundle holds {names}, not {list(BUNDLE_NAMES)}")
        for name in BUNDLE_NAMES:
            (target / name).unlink(missing_ok=True)  # a model.json of an earlier job must not stay
            if name in names:
                (target / name).write_bytes(bundle.read(name))


def sized(entry, what: str) -> tuple[int, str]:
    """(bytes, sha256) of a file the server lists; a listing that does not say both is the server's error."""
    size = entry.get("bytes", entry.get("bundleBytes")) if isinstance(entry, dict) else None
    digest = entry.get("sha256", entry.get("bundleSha256")) if isinstance(entry, dict) else None
    if type(size) is not int or size < 0 or not isinstance(digest, str) or len(digest) != 64:
        raise fmt.JobError(f"the server lists {what} without a size and SHA-256")
    return size, digest


def listed_files(job_id: str, listing) -> list[tuple[str, str, int, str]]:
    """(route, name, bytes, sha256) of the manifest and every scan file the listing names."""
    if not isinstance(listing, dict) or not isinstance(listing.get("files"), list):
        raise fmt.JobError("the server's scan listing has no file list")
    manifest = {"bytes": listing.get("manifestBytes"), "sha256": listing.get("manifestSha256")}
    files = [(f"/api/runners/jobs/{job_id}/scan/manifest", "manifest.json", *sized(manifest, "the manifest"))]
    for entry in listing["files"]:
        name = fmt.safe_relative(entry.get("name") if isinstance(entry, dict) else None, "scan file")
        files.append((f"/api/runners/jobs/{job_id}/scan/files/{quote(name, safe='/')}", name, *sized(entry, name)))
    return files


def bundle(api, claim: dict, work: Path, stop) -> Path:
    """Downloads and unpacks this job's bundle; returns the folder with job.json and model.json."""
    job_id = claim["jobId"]
    size, digest = sized(claim, "the job bundle")
    archive = work / "bundles" / f"{job_id}.zip"
    retried(lambda: download.fetch(api, f"/api/runners/jobs/{job_id}/bundle", archive, size, digest, stop),
            "bundle", stop)
    unpack_bundle(archive, work / "bundle")
    return work / "bundle"


def scan_files(api, job_id: str, scan: Path, progress: Progress, stop):
    """manifest.json and every file of the scan into `scan`; files there already and whole are skipped."""
    files = listed_files(job_id, retried(lambda: api.scan_files(job_id), "scan listing", stop))
    total, done = sum(f[2] for f in files) or 1, 0
    for index, (path, name, size, digest) in enumerate(files, 1):
        progress.detail = f"scan file {index} of {len(files)}"
        retried(lambda: download.fetch(api, path, scan / name, size, digest, stop), name, stop)
        done += size
        progress.fraction = done / total
    return len(files)


def upload(api, job_id: str, archive: Path, progress: Progress, stop):
    """PUTs the result zip; returns once the server took it, else raises (Rejected, Gone, Transient after the tries)."""
    size = archive.stat().st_size
    progress.stage, progress.fraction, progress.detail = "upload", 0.0, f"{size >> 20} MB"

    def send():
        try:
            with open(archive, "rb") as body:
                with api.request("PUT", f"/api/runners/jobs/{job_id}/result", body,
                                 {"Content-Type": "application/zip"}, timeout=600, length=size) as response:
                    if (answer(response) or {}).get("ok") is not True:  # the result is deleted here once it is there
                        raise Transient("the server did not say that it has the result")
        except NETWORK as error:
            raise Transient(f"upload: connection lost ({error})") from None
        progress.fraction = 1.0
    retried(send, "upload", stop)
