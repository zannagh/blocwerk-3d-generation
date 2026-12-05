"""The result zip passes the server's check and carries only what the import reads."""

import json
import zipfile

import pytest

from job_fixture import bundle, output, server_check
from scanpipe.job import format as fmt, result


def build(tmp_path, **changes):
    job = fmt.read_job(bundle(tmp_path, **changes) / "job.json")
    return job, tmp_path / "result.zip"


def test_zip_passes_the_servers_check(tmp_path):
    job, dest = build(tmp_path)
    out = output(tmp_path / "out")
    doc = result.build(out, job, "scan-process 0.1.0 (abc1234)", dest)
    assert server_check(dest) == doc
    names = [f["name"] for f in doc["files"]]
    assert names == sorted([
        "poses.json", "ortho/facets-world.json", "ortho/facet-3.jpg", "photos/photos.json", "photos/p01.jpg",
        "photos/p02.jpg", "place/model.json", "place/placement.json", "web/mesh.gltf.json", "web/mesh-texture.jpg",
        "viewer/viewer.json", "viewer/tiles/p01/x1/0_0.webp", "viewer/mesh/0.bwm", "cloud/point-cloud.ply"])
    with zipfile.ZipFile(dest) as archive:
        assert archive.namelist()[0] == "result.json"
        kinds = {i.filename: i.compress_type for i in archive.infolist()}
    assert kinds["ortho/facet-3.jpg"] == zipfile.ZIP_STORED and kinds["poses.json"] == zipfile.ZIP_DEFLATED
    assert not (tmp_path / "result.zip.part").exists()


def test_only_the_jobs_photos_go(tmp_path):
    job, dest = build(tmp_path, photos=[{"file": "photos/p02.jpg", "name": "p02", "col": 0, "row": 0}])
    doc = result.build(output(tmp_path / "out"), job, "v", dest)
    assert [f["name"] for f in doc["files"] if f["name"].startswith("photos/")] == ["photos/p02.jpg",
                                                                                   "photos/photos.json"]


def test_links_are_left_out(tmp_path):
    job, dest = build(tmp_path)
    out = output(tmp_path / "out")
    (out / "viewer" / "tiles" / "link.webp").symlink_to(tmp_path / "bundle" / "job.json")
    doc = result.build(out, job, "v", dest)
    assert "viewer/tiles/link.webp" not in [f["name"] for f in doc["files"]]


@pytest.mark.parametrize("skip, words", [
    (("viewer/viewer.json",), "viewer/viewer.json"),
    (("photos/p02.jpg",), "photos/p02.jpg"),
    (("web/mesh.gltf.json",), "web/mesh.gltf.json"),
    (("poses.json",), "poses.json"),
])
def test_refuses_an_output_without_what_the_import_needs(tmp_path, skip, words):
    job, dest = build(tmp_path)
    with pytest.raises(result.ResultError, match=words):
        result.build(output(tmp_path / "out", skip=skip), job, "v", dest)
    assert not dest.exists()


def test_without_photos_no_viewer_is_needed(tmp_path):
    job, dest = build(tmp_path, photos=[])
    out = output(tmp_path / "out", skip=("viewer/viewer.json", "photos/photos.json"))
    doc = result.build(out, job, "v", dest)
    assert "photos/p01.jpg" not in [f["name"] for f in doc["files"]]


def test_refuses_poses_of_another_scan(tmp_path):
    job, dest = build(tmp_path)
    out = output(tmp_path / "out")
    (out / "poses.json").write_text(json.dumps({"scanId": "other"}), encoding="utf-8")
    with pytest.raises(result.ResultError, match="of scan other"):
        result.build(out, job, "v", dest)


def test_scan_ids_match_whatever_their_case(tmp_path):
    job, dest = build(tmp_path)
    out = output(tmp_path / "out")
    (out / "poses.json").write_text(json.dumps({"scanId": job.scan_id.upper()}), encoding="utf-8")
    assert result.build(out, job, "v", dest)["scanId"] == job.scan_id
