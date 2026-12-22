"""Runs COLMAP in a CUDA Docker image on this machine (Linux, or a Linux distro on Windows driving Docker Desktop).

A job's files live in its own Docker volume: `push` streams them in as a tar (links are followed, so linked keyframes
arrive as files), `pull` streams results back. Nothing is bind-mounted, so it also works where the client cannot see
the distro's files (docker.exe called from that distro without Docker Desktop's integration). The image must be on the
machine already; nothing is pulled.
"""

import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .runner import read_peaks, run_logged

WINDOWS_DOCKER = "/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"
WORK = "/work"
LABEL = "scanpipe.job"  # names the job volume on every container, so a stopped job's containers can be found
# runs colmap, samples GPU memory every 5 s and reports it with the container's peak memory (file cache included)
SAMPLED = """
(v=0; while true; do g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1)
if [ "${g:-0}" -gt "$v" ]; then v=$g; echo "$v" > /tmp/vram; fi; sleep 5; done) & sampler=$!
colmap "$@"; rc=$?
kill $sampler 2>/dev/null
echo "PEAKS $(cat /tmp/vram 2>/dev/null || echo 0) $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo 0)"
exit $rc
"""


def find_docker() -> str:
    """The first docker client that reaches an engine: SCAN_DOCKER alone when set."""
    chosen = os.environ.get("SCAN_DOCKER")
    for candidate in [chosen] if chosen else ["docker", "docker.exe", WINDOWS_DOCKER]:
        path = shutil.which(candidate)
        if path and subprocess.run([path, "version", "--format", "{{.Server.Version}}"], stdin=subprocess.DEVNULL,
                                   capture_output=True).returncode == 0:
            return path
    raise SystemExit("[colmap] no docker client reaches an engine; is Docker running? (SCAN_DOCKER names the client)")


def check_image(image: str) -> str:
    """The docker client, after checking that an engine answers and `image` is on this machine (nothing is pulled)."""
    docker = find_docker()
    if subprocess.run([docker, "image", "inspect", "--format", "{{.Id}}", image], stdin=subprocess.DEVNULL,
                      capture_output=True).returncode != 0:
        raise SystemExit(f"[colmap] the image {image} is not on this machine: docker pull {image}")
    return docker


def run_mark(out: Path) -> str:
    """Ends the volume names of one output folder: two runs of a scan keep their own volumes."""
    return hashlib.sha256(os.path.realpath(out).encode()).hexdigest()[:6]


def remove_volumes(out: Path) -> list[str]:
    """Removes the volumes of every stage that ran for the output folder `out` (which may be gone already), and
    containers still using them; their names. RuntimeError when Docker does not answer or refuses."""
    def ask(*args: str) -> list[str]:
        return subprocess.run([docker, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              check=True).stdout.split()
    try:
        docker = find_docker()
        names = [name for name in ask("volume", "ls", "-q", "--filter", "name=scanpipe-")
                 if name.startswith("scanpipe-") and name.endswith(f"-{run_mark(out)}")]
        for name in names:
            containers = ask("ps", "-aq", "--filter", f"label={LABEL}={name}")
            if containers:
                ask("rm", "-f", *containers)
            ask("volume", "rm", "-f", name)
    except (SystemExit, OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"the scan's Docker volumes: {error}") from error
    return names


class DockerRunner:
    gpu = True

    def __init__(self, workdir: Path, job: str, image: str):
        self.workdir = workdir
        self.volume = f"scanpipe-{job}"
        self.image = image
        self.peaks = {}
        self.docker = find_docker()

    def _container(self, entrypoint: str, *args: str, extra: tuple = ()) -> list[str]:
        return [self.docker, "run", "--rm", "--pull", "never", "--network", "none", "--label", f"{LABEL}={self.volume}",
                *extra,
                "-v", f"{self.volume}:{WORK}", "-w", WORK, "--entrypoint", entrypoint, self.image, *args]

    def colmap(self, *args: str, log: str | None = None):
        log_path = self.workdir / (log or "colmap.log")
        run_logged(self._container("bash", "-c", SAMPLED, "colmap", *args, extra=("--gpus", "all")), log=log_path)
        read_peaks(log_path, self.peaks)

    def mkdir(self, rel: str):
        run_logged(self._container("mkdir", "-p", rel))

    def push(self, *rel: str):
        command = self._container("tar", "-xf", "-", "-C", WORK, extra=("-i",))
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            broken = None
            try:
                with tarfile.open(fileobj=process.stdin, mode="w|", dereference=True) as archive:
                    for r in rel:
                        archive.add(self.workdir / r, arcname=Path(r).as_posix())
            except BrokenPipeError as error:  # docker gave up (no such image, volume); its message says why
                broken = error
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                code = process.wait()
            if code:
                errors.seek(0)
                raise subprocess.CalledProcessError(code, command, stderr=errors.read()[-2000:].decode(errors="replace"))
            if broken:
                raise broken

    def pull(self, *rel: str):
        command = self._container("tar", "-cf", "-", "-C", WORK, *[Path(r).as_posix() for r in rel])
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                archive.extractall(self.workdir, filter="data")
            process.stdout.read()  # the padding after the archive's end
        except tarfile.ReadError:
            if process.wait() == 0:
                raise
        finally:
            process.stdout.close()
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)

    def sizes(self, rel: str) -> dict[str, int]:
        """{file name: bytes} of the files directly in a job folder (none when it is not there)."""
        script = 'cd "$1" 2>/dev/null || exit 0; for f in *; do [ -f "$f" ] && echo "$(wc -c < "$f" | tr -d " ") $f"; done; true'
        done = subprocess.run(self._container("sh", "-c", script, "sizes", rel), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, check=True)
        return {name: int(size) for size, name in (line.split(" ", 1) for line in done.stdout.splitlines())}

    def remove(self, *rel: str):
        run_logged(self._container("rm", "-f", "--", *rel))

    def remove_containers(self):
        """Removes this job's containers that are still running (a stopped pipeline leaves COLMAP behind otherwise:
        ending the docker client does not end its container)."""
        found = subprocess.run([self.docker, "ps", "-aq", "--filter", f"label={LABEL}={self.volume}"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout.split()
        if found:
            run_logged([self.docker, "rm", "-f", *found])
        return found

    def reset(self):
        """An empty job: a rerun must not see an earlier database or model."""
        self.cleanup()
        run_logged([self.docker, "volume", "create", self.volume])

    def cleanup(self):
        run_logged([self.docker, "volume", "rm", "-f", self.volume])
