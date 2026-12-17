"""Runs COLMAP either on this machine or on the GPU host (Windows, over `ssh gpu-host`); docker_runner runs it in an image.

A job has a local work directory and, on the GPU host, a mirror under C:\\scan-work\\<job>. COLMAP
arguments use paths relative to the work directory and run with it as the current directory.
On the GPU host, COLMAP is the official portable CUDA build in C:\\scan-work\\tools\\colmap (nothing is
installed). All ssh/scp calls share one ControlMaster connection, so an SSH agent that asks for
approval asks at most once; SCAN_GPU_IDENTITY_AGENT names the agent socket when needed.
Data moves with scp.
"""

import os
import subprocess
import time
from pathlib import Path

GPU_HOST = os.environ.get("SCAN_GPU_HOST", "gpu-host")
GPU_ROOT = os.environ.get("SCAN_GPU_ROOT", "C:/scan-work")
GPU_COLMAP = f"{GPU_ROOT}/tools/colmap/bin/colmap.exe"


def ssh_options() -> list[str]:
    opts = ["-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPersist=12h",
            "-o", "ControlPath=~/.ssh/scanpipe-%C", "-o", "LogLevel=ERROR"]
    agent = os.environ.get("SCAN_GPU_IDENTITY_AGENT")
    return opts + (["-o", f"IdentityAgent={agent}"] if agent else [])


class LocalRunner:
    gpu = False

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.peaks = {}

    def colmap(self, *args: str, log: str | None = None):
        run_logged(["colmap", *args], cwd=self.workdir, log=self.workdir / log if log else None)

    def reset(self):
        pass

    def push(self, *rel: str):
        pass

    def mkdir(self, rel: str):
        (self.workdir / rel).mkdir(parents=True, exist_ok=True)

    def pull(self, *rel: str):
        pass


class RemoteRunner:
    gpu = True

    def __init__(self, workdir: Path, job: str):
        self.workdir = workdir
        self.remote = f"{GPU_ROOT}/{job}"
        self.peaks = {}
        self.ssh("New-Item -ItemType Directory -Force -Path '{}' | Out-Null".format(self.remote))

    def ssh(self, command: str, log: Path | None = None):
        run_logged(["ssh", *ssh_options(), GPU_HOST, command], log=log)

    def colmap(self, *args: str, log: str | None = None):
        inner = " ".join("'" + a.replace("'", "''") + "'" for a in args)
        peak_file = f"{self.remote}/peaks.txt"
        sampler = ("$j = Start-Job -ArgumentList '" + peak_file + "' -ScriptBlock { param($p) $v = 0; $w = 0; "
                   "while ($true) { $g = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); "
                   "if ($g -gt $v) { $v = $g }; $c = (Get-Process colmap -ErrorAction SilentlyContinue | "
                   "Measure-Object WorkingSet64 -Sum).Sum; if ($c -gt $w) { $w = $c }; "
                   "Set-Content $p ([string]$v + ' ' + [string]$w); Start-Sleep 5 } }; ")
        command = (sampler + f"Set-Location '{self.remote}'; & '{GPU_COLMAP}' {inner}; $rc = $LASTEXITCODE; "
                   f"Stop-Job $j; Remove-Job $j; 'PEAKS ' + (Get-Content '{peak_file}' -ErrorAction SilentlyContinue); "
                   "exit $rc")
        log_path = self.workdir / (log or "colmap.log")
        self.ssh(command, log=log_path)
        read_peaks(log_path, self.peaks)

    def reset(self):
        """An empty job folder on the GPU host."""
        self.cleanup()
        self.ssh(f"New-Item -ItemType Directory -Force -Path '{self.remote}' | Out-Null")

    def push(self, *rel: str):
        for r in rel:
            src = self.workdir / r
            parent = f"{self.remote}/{Path(r).parent.as_posix()}".rstrip("/.")
            self.ssh(f"New-Item -ItemType Directory -Force -Path '{parent}' | Out-Null")
            run_logged(["scp", "-q", "-r", *ssh_options(), str(src), f"{GPU_HOST}:{parent}/"])

    def mkdir(self, rel: str):
        self.ssh(f"New-Item -ItemType Directory -Force -Path '{self.remote}/{rel}' | Out-Null")

    def pull(self, *rel: str):
        for r in rel:
            dst = (self.workdir / r).parent
            dst.mkdir(parents=True, exist_ok=True)
            run_logged(["scp", "-q", "-r", *ssh_options(), f"{GPU_HOST}:{self.remote}/{r}", str(dst)])

    def cleanup(self):
        self.ssh(f"if (Test-Path '{self.remote}') {{ Remove-Item -Recurse -Force '{self.remote}' }}")


def read_peaks(log_path: Path, peaks: dict):
    """Adds the last `PEAKS <GPU MiB> <RAM bytes>` line of a COLMAP log to `peaks`."""
    lines = [x for x in log_path.read_text(errors="ignore", encoding="utf-8").splitlines() if x.startswith("PEAKS ")]
    parts = lines[-1].split()[1:] if lines else []
    if len(parts) == 2:
        peaks["vram_mib"] = max(peaks.get("vram_mib", 0), int(parts[0]))
        peaks["colmap_ram_gb"] = max(peaks.get("colmap_ram_gb", 0), round(int(parts[1]) / 2 ** 30, 2))


def run_logged(command: list[str], cwd: Path | None = None, log: Path | None = None):
    start = time.time()
    if log is None:
        subprocess.run(command, cwd=cwd, check=True, stdin=subprocess.DEVNULL)
    else:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            subprocess.run(command, cwd=cwd, check=True, stdin=subprocess.DEVNULL, stdout=handle,
                           stderr=subprocess.STDOUT)
            handle.write(f"# {time.time() - start:.0f} s\n")
