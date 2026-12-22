"""The result zip passes the server's check and carries only what the import reads."""

import json
import zipfile

import pytest

from job_fixture import bundle, output, server_check
from scanpipe.job import format as fmt, result


class Case:
    def __init__(self, tmp_path, skip=(), **changes):
        folder = bundle(tmp_path, **changes)
        self.job = fmt.read_job(folder / "job.json")
        self.model = folder / "model.json"
        self.out = output(tmp_path / "out", skip=skip, model=self.model)
        self.dest = tmp_path / "result.zip"

    def build(self):
        return result.build(self.out, self.job, self.model, "scan-process 0.1.0 (abc1234)", self.dest)


def names(doc):
    return [f["name"] for f in doc["files"]]


def test_zip_passes_the_servers_check(tmp_path):
    case = Case(tmp_path)
    doc = case.build()
    assert server_check(case.dest) == doc
    assert names(doc) == sorted([
        "poses.json", "ortho/facets-world.json", "ortho/facet-3.jpg", "photos/photos.json", "photos/p01.jpg",
        "photos/p02.jpg", "place/model.json", "place/placement.json", "web/mesh.gltf.json", "web/mesh-texture.jpg",
        "viewer/viewer.json", "viewer/tiles/p01/x1/0_0.webp", "viewer/mesh/texture.jpg", "viewer/mesh/0.bwm",
        "cloud/point-cloud.ply"])
    with zipfile.ZipFile(case.dest) as archive:
        assert archive.namelist()[0] == "result.json"
        kinds = {i.filename: i.compress_type for i in archive.infolist()}
    assert kinds["ortho/facet-3.jpg"] == zipfile.ZIP_STORED and kinds["poses.json"] == zipfile.ZIP_DEFLATED
    assert not (tmp_path / "result.zip.part").exists()


def test_only_the_jobs_photos_go(tmp_path):
    case = Case(tmp_path, photos=[{"file": "photos/p02.jpg", "name": "p02", "col": 0, "row": 0}])
    assert [n for n in names(case.build()) if n.startswith("photos/")] == ["photos/p02.jpg", "photos/photos.json"]


def test_a_photos_distances_go_with_it(tmp_path):
    case = Case(tmp_path, photos=[{"file": "photos/p02.jpg", "name": "p02", "col": 0, "row": 0}])
    for name in ("p01", "p02"):
        (case.out / "photos" / f"{name}.dist").write_bytes(b"BWD1")
    doc = case.build()
    assert server_check(case.dest) == doc
    assert [n for n in names(doc) if n.endswith(".dist")] == ["photos/p02.dist"]


def test_viewer_files_are_those_viewer_json_names(tmp_path):
    case = Case(tmp_path)
    (case.out / "viewer" / "tiles" / "p01" / "x1" / "link.webp").symlink_to(case.model)
    doc = json.loads((case.out / "viewer" / "viewer.json").read_text())
    doc["mesh"]["chunks"].append({"file": "../../poses.json"})
    doc["photos"][0]["levels"]["1"].append("link")
    (case.out / "viewer" / "viewer.json").write_text(json.dumps(doc))
    viewer = [n for n in names(case.build()) if n.startswith("viewer/")]
    assert viewer == ["viewer/mesh/0.bwm", "viewer/mesh/texture.jpg", "viewer/tiles/p01/x1/0_0.webp",
                      "viewer/viewer.json"]


@pytest.mark.parametrize("skip, words", [
    (("viewer/viewer.json",), "viewer/viewer.json"),
    (("photos/p02.jpg",), "photos/p02.jpg"),
    (("web/mesh.gltf.json",), "web/mesh.gltf.json"),
    (("poses.json",), "poses.json"),
])
def test_refuses_an_output_without_what_the_import_needs(tmp_path, skip, words):
    case = Case(tmp_path, skip=skip)
    with pytest.raises(result.ResultError, match=words):
        case.build()
    assert not case.dest.exists()


def test_without_photos_no_viewer_is_needed(tmp_path):
    case = Case(tmp_path, skip=("viewer/viewer.json", "photos/photos.json"), photos=[])
    assert "photos/p01.jpg" not in names(case.build())


def test_refuses_poses_of_another_scan(tmp_path):
    case = Case(tmp_path)
    (case.out / "poses.json").write_text(json.dumps({"scanId": "other"}), encoding="utf-8")
    with pytest.raises(result.ResultError, match="of scan other"):
        case.build()


def test_scan_ids_match_whatever_their_case(tmp_path):
    case = Case(tmp_path)
    (case.out / "poses.json").write_text(json.dumps({"scanId": case.job.scan_id.upper()}), encoding="utf-8")
    assert case.build()["scanId"] == case.job.scan_id


def test_refuses_an_output_placed_on_another_model(tmp_path):
    case = Case(tmp_path)
    (case.out / ".done" / "place.json").write_text(json.dumps({"inputs": {"model": "0123456789abcdef"}}))
    with pytest.raises(result.ResultError, match="not placed on the job's model"):
        case.build()
    (case.out / ".done" / "place.json").unlink()
    with pytest.raises(result.ResultError, match="not placed on the job's model"):
        case.build()


def test_refuses_a_bundle_model_that_is_not_the_jobs(tmp_path):
    case = Case(tmp_path)
    case.model.write_text('{"segments": [1]}')
    with pytest.raises(result.ResultError, match="not the job's model"):
        case.build()


@pytest.mark.parametrize("limit, value, words", [
    ("MAX_ENTRIES", 10, "at most 10"),
    ("MAX_UNPACKED", 100, "unpacks"),
    ("MAX_ZIP", 1000, "the server takes"),
])
def test_keeps_to_the_servers_limits(tmp_path, monkeypatch, limit, value, words):
    case = Case(tmp_path)
    monkeypatch.setattr(fmt, limit, value)
    with pytest.raises(result.ResultError, match=words):
        case.build()
    assert not case.dest.exists() and not (tmp_path / "result.zip.part").exists()


def row_export(path, document: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"Id": "f807", "WallId": "e095", "Json": document.decode("utf-8")}), encoding="utf-8")
    return path


def test_placed_with_an_exported_row_of_the_same_model(tmp_path):
    case = Case(tmp_path)
    row = row_export(tmp_path / "row" / "model.json", case.model.read_bytes())
    output(case.out, model=row)  # `place` used the row
    with pytest.raises(result.ResultError, match="not placed on the job's model"):
        case.build()
    doc = result.build(case.out, case.job, case.model, "v", case.dest, placed_with=row)
    assert server_check(case.dest) == doc


def test_placed_with_refuses_another_model_or_file(tmp_path):
    case = Case(tmp_path)
    row = row_export(tmp_path / "row" / "model.json", b'{"segments": [1]}')
    output(case.out, model=row)
    with pytest.raises(result.ResultError, match="another wall model"):
        result.build(case.out, case.job, case.model, "v", case.dest, placed_with=row)
    other = row_export(tmp_path / "other" / "model.json", case.model.read_bytes())
    with pytest.raises(result.ResultError, match="did not use"):
        result.build(case.out, case.job, case.model, "v", case.dest, placed_with=other)


def test_a_document_is_a_file_or_a_rows_json_field(tmp_path):
    plain = tmp_path / "plain.json"
    plain.write_bytes(b'{"segments": []}')
    assert result.document(plain) == b'{"segments": []}'
    assert result.document(row_export(tmp_path / "row.json", "{\"name\": \"Dachschräge\"}".encode())) == \
        "{\"name\": \"Dachschräge\"}".encode()


def test_a_row_whose_json_is_no_string_is_refused(tmp_path):
    row = tmp_path / "row.json"
    row.write_text(json.dumps({"Id": "f807", "Json": {"segments": []}}), encoding="utf-8")
    with pytest.raises(result.ResultError, match="not a string"):
        result.document(row)
