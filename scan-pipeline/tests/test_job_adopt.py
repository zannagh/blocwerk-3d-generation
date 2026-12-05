"""Taking the first stages of an earlier run of the same scan into a job."""

import json
import os

import pytest

from job_fixture import SCAN, output
from scanpipe import cli, stages
from scanpipe.job import adopt

FIRST = ["keyframes", "sfm", "poses", "dense", "surface"]


def earlier(tmp_path):
    source = output(tmp_path / "earlier")
    for part in ("keyframes/images/f000001.jpg", "sfm/db.db", "surface/mesh.ply", "dense/mvs1600/huge.bin"):
        (source / part).parent.mkdir(parents=True, exist_ok=True)
        (source / part).write_text(part, encoding="utf-8")
    (source / ".done").mkdir()
    (source / ".done" / "sfm.json").write_text(json.dumps({"seconds": 1979, "host": "docker", "stats": {"n": 1},
                                                            "inputs": "old"}), encoding="utf-8")
    return source


def test_brings_the_stages_and_marks_them_done(tmp_path):
    source, out = earlier(tmp_path), tmp_path / "work" / "out"
    brought = adopt.adopt(source, out, FIRST, SCAN)
    assert brought == ["keyframes", "sfm", "poses.json", "keyframe-poses.npz", "dense/fused.ply", "surface"]
    assert (out / "keyframes" / "images" / "f000001.jpg").exists() and (out / "surface" / "mesh.ply").exists()
    assert not (out / "dense" / "mvs1600").exists() and not (out / "ortho").exists()
    assert os.stat(out / "sfm" / "db.db").st_ino == os.stat(source / "sfm" / "db.db").st_ino  # linked, not copied
    sfm = json.loads((out / ".done" / "sfm.json").read_text(encoding="utf-8"))
    assert sfm["seconds"] == 1979 and sfm["inputs"] is None and sfm["adopted"] == str(source.resolve())
    for name in FIRST:  # the job's run takes them as finished
        assert cli.finished(out / ".done" / f"{name}.json", stages.STAGES[name], None)


@pytest.mark.parametrize("names", [["sfm"], ["keyframes", "poses"], []])
def test_only_in_order_from_the_first(tmp_path, names):
    with pytest.raises(adopt.AdoptError, match="in order"):
        adopt.adopt(earlier(tmp_path), tmp_path / "out", names, SCAN)


def test_refuses_another_scan(tmp_path):
    with pytest.raises(adopt.AdoptError, match="the job's is other"):
        adopt.adopt(earlier(tmp_path), tmp_path / "out", FIRST, "other")


def test_refuses_what_is_missing_or_there_already(tmp_path):
    source = earlier(tmp_path)
    (source / "dense" / "fused.ply").unlink()
    with pytest.raises(adopt.AdoptError, match="lacks dense/fused.ply"):
        adopt.adopt(source, tmp_path / "out", FIRST, SCAN)
    adopt.adopt(source, tmp_path / "out", FIRST[:2], SCAN)
    with pytest.raises(adopt.AdoptError, match="there already"):
        adopt.adopt(source, tmp_path / "out", FIRST[:2], SCAN)


def test_scan_ids_match_whatever_their_case(tmp_path):
    assert adopt.adopt(earlier(tmp_path), tmp_path / "out", FIRST[:3], SCAN.upper())
