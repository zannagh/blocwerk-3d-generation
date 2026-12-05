"""Taking the first stages of an earlier run of the same scan into a job."""

import json
import os
from pathlib import Path

import pytest

from job_fixture import SCAN, output
from scanpipe import cli, stages
from scanpipe.job import adopt

FIRST = ["keyframes", "sfm", "poses", "dense", "surface"]


def earlier(tmp_path, marked=FIRST):
    """A finished earlier run; `marked` are the stages it left a done marker for."""
    source = output(tmp_path / "earlier")
    for part in ("keyframes/keyframes.json", "keyframes/images/f000001.jpg", "sfm/sparse/cameras.bin", "sfm/db.db",
                 "surface/mesh.ply", "dense/mvs1600/huge.bin"):
        (source / part).parent.mkdir(parents=True, exist_ok=True)
        (source / part).write_text(part, encoding="utf-8")
    (source / ".done").mkdir()
    for name in marked:
        (source / ".done" / f"{name}.json").write_text(json.dumps({"seconds": 1979, "host": "docker",
                                                                    "stats": {"n": 1}, "inputs": "old"}))
    return source


def test_brings_the_stages_and_marks_them_done(tmp_path):
    source, out = earlier(tmp_path), tmp_path / "work" / "out"
    brought = adopt.adopt(source, out, FIRST, SCAN)
    assert brought == ["keyframes", "sfm", "poses.json", "keyframe-poses.npz", "dense/fused.ply", "surface"]
    assert (out / "keyframes" / "images" / "f000001.jpg").exists() and (out / "surface" / "mesh.ply").exists()
    assert not (out / "dense" / "mvs1600").exists() and not (out / "ortho").exists()
    assert os.stat(out / "sfm" / "db.db").st_ino != os.stat(source / "sfm" / "db.db").st_ino  # copied, not linked
    sfm = json.loads((out / ".done" / "sfm.json").read_text(encoding="utf-8"))
    assert sfm["seconds"] == 1979 and sfm["inputs"] is None and sfm["adopted"] == str(source.resolve())
    assert adopt.adopted(out) == {name: "marked" for name in FIRST}
    for name in FIRST:  # the job's run takes them as finished
        assert cli.finished(out / ".done" / f"{name}.json", stages.STAGES[name], None)


def test_a_rerun_does_not_change_the_earlier_run(tmp_path):
    source, out = earlier(tmp_path), tmp_path / "out"
    adopt.adopt(source, out, FIRST, SCAN)
    with open(out / "surface" / "mesh.ply", "w", encoding="utf-8") as handle:  # a stage writes in place
        handle.write("new")
    assert (source / "surface" / "mesh.ply").read_text(encoding="utf-8") == "surface/mesh.ply"


def test_stages_the_earlier_run_did_not_mark_need_trust(tmp_path):
    source = earlier(tmp_path, marked=["keyframes", "poses"])
    with pytest.raises(adopt.AdoptError, match="did not mark sfm, dense, surface finished"):
        adopt.adopt(source, tmp_path / "out", FIRST, SCAN)
    assert not (tmp_path / "out").exists()
    adopt.adopt(source, tmp_path / "out", FIRST, SCAN, trust=True)
    assert adopt.adopted(tmp_path / "out") == {"keyframes": "marked", "sfm": "trusted", "poses": "marked",
                                               "dense": "trusted", "surface": "trusted"}


@pytest.mark.parametrize("part", ["sfm/sparse/cameras.bin", "dense/fused.ply", "surface/mesh.ply",
                                  "keyframes/keyframes.json"])
def test_even_trusted_stages_need_their_files(tmp_path, part):
    source = earlier(tmp_path, marked=[])
    (source / part).write_text("", encoding="utf-8")
    if part.startswith("sfm/"):
        (source / part).unlink()
    with pytest.raises(adopt.AdoptError, match="lacks or has empty"):
        adopt.adopt(source, tmp_path / "out", FIRST, SCAN, trust=True)


@pytest.mark.parametrize("names", [["sfm"], ["keyframes", "poses"], []])
def test_only_in_order_from_the_first(tmp_path, names):
    with pytest.raises(adopt.AdoptError, match="in order"):
        adopt.adopt(earlier(tmp_path), tmp_path / "out", names, SCAN)


@pytest.mark.parametrize("names", [FIRST, FIRST[:1], FIRST[:2]])
def test_the_scan_is_checked_on_every_adopt(tmp_path, names):
    with pytest.raises(adopt.AdoptError, match="the job's is other"):
        adopt.adopt(earlier(tmp_path), tmp_path / "out", names, "other")


def test_a_run_without_poses_cannot_say_its_scan(tmp_path):
    source = earlier(tmp_path)
    (source / "poses.json").unlink()
    with pytest.raises(adopt.AdoptError, match="cannot tell which scan"):
        adopt.adopt(source, tmp_path / "out", FIRST[:2], SCAN)


def test_an_unreadable_poses_file_is_refused(tmp_path):
    source = earlier(tmp_path)
    (source / "poses.json").write_text("{", encoding="utf-8")
    with pytest.raises(adopt.AdoptError, match="cannot be read"):
        adopt.adopt(source, tmp_path / "out", FIRST[:2], SCAN)


def test_an_adopt_cut_short_can_be_done_again(tmp_path, monkeypatch):
    source, out = earlier(tmp_path), tmp_path / "out"
    real = adopt.shutil.copytree

    def dies(src, dst, *args, **kw):
        if Path(src).name == "sfm":
            real(src, dst, *args, **kw)
            raise OSError("disk full")
        return real(src, dst, *args, **kw)
    monkeypatch.setattr(adopt.shutil, "copytree", dies)
    with pytest.raises(OSError):
        adopt.adopt(source, out, FIRST, SCAN)
    assert (out / "keyframes").exists() and (out / "sfm.adopting").exists() and not (out / "sfm").exists()
    assert not (out / ".done").exists()
    monkeypatch.setattr(adopt.shutil, "copytree", real)
    adopt.adopt(source, out, FIRST, SCAN)
    assert (out / "sfm" / "db.db").exists() and not (out / "sfm.adopting").exists()


def test_refuses_what_is_there_already(tmp_path):
    source = earlier(tmp_path)
    adopt.adopt(source, tmp_path / "out", FIRST[:2], SCAN)
    with pytest.raises(adopt.AdoptError, match="there already"):
        adopt.adopt(source, tmp_path / "out", FIRST[:2], SCAN)


def test_scan_ids_match_whatever_their_case(tmp_path):
    assert adopt.adopt(earlier(tmp_path), tmp_path / "out", FIRST[:3], SCAN.upper())
