"""What stays on the runner after a job, and when it goes."""

import os
import threading

import pytest

from runner_fixture import serve, setup, state  # noqa: F401  (setup is a fixture)
from fake_runner_server import FakeServer
from scanpipe.scanrunner import leftovers, loop

DAY = 86400.0
NOW = 2_000_000_000.0


def scan(root, name, age, instance="blocwerk.app"):
    """A work folder whose newest file is `age` seconds old."""
    folder = root / instance / name
    (folder / "scan" / "photos").mkdir(parents=True)
    file = folder / "scan" / "photos" / "p01.heic"
    file.write_bytes(b"x")
    for path in (file, file.parent, folder / "scan", folder):
        os.utime(path, (NOW - age, NOW - age))
    return folder


def test_a_scan_unused_for_three_days_goes_and_a_newer_one_stays(tmp_path):
    old, new = scan(tmp_path, "scan-old", 3 * DAY + 1), scan(tmp_path, "scan-new", 3 * DAY - 60)
    other = scan(tmp_path, "scan-other", 9 * DAY, instance="experimental.blocwerk.app")
    assert leftovers.sweep(tmp_path, now=NOW) == ["scan-old", "scan-other"]
    assert not old.exists() and not other.exists() and new.exists()


def test_one_recent_file_deep_inside_keeps_the_folder(tmp_path):
    folder = scan(tmp_path, "scan-a", 9 * DAY)
    os.utime(folder / "scan" / "photos" / "p01.heic", (NOW - 60, NOW - 60))
    assert leftovers.sweep(tmp_path, now=NOW) == [] and folder.exists()


def test_nothing_else_is_touched_and_no_link_is_followed(tmp_path):
    root, outside = tmp_path / "jobs", scan(tmp_path, "scan-mine", 9 * DAY, instance="elsewhere")
    keys = scan(root, "keys", 9 * DAY)
    (root / "blocwerk.app" / "scan-link").symlink_to(outside)
    (root / "linked").symlink_to(outside.parent)
    assert leftovers.sweep(root, now=NOW) == []
    assert keys.exists() and (outside / "scan" / "photos" / "p01.heic").exists()


def test_a_root_that_is_not_there_yet_is_fine(tmp_path):
    assert leftovers.sweep(tmp_path / "none", now=NOW) == []


@pytest.mark.parametrize("held", [False, True])
def test_the_loop_sweeps_before_it_looks_for_work_but_never_beside_a_running_job(setup, tmp_path, monkeypatch, held):  # noqa: F811
    seen = []
    monkeypatch.setattr(leftovers, "sweep", lambda root, keep: seen.append((root, keep)))
    monkeypatch.setattr(loop.BusyLock, "held", lambda self: held)
    with FakeServer(state()) as server:
        serve([server], tmp_path, setup, monkeypatch, threading.Event(), once=True)
    assert seen == ([] if held else [(setup.root, setup.keep)])
