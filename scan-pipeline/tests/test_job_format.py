"""job.json as the server writes it, and what job mode refuses."""

import json

import pytest

from job_fixture import JOB, SCAN, bundle, job_doc
from scanpipe.job import format as fmt


def read(tmp_path, **changes):
    return fmt.read_job(bundle(tmp_path, **changes) / "job.json")


def test_reads_the_servers_example(tmp_path):
    job = read(tmp_path)
    assert (job.job_id, job.scan_id, job.wall_id, job.requested_by) == (JOB, SCAN, "a3d2", "e7b1")
    assert job.model_file == "model.json" and job.model_id == "9c4a"
    assert [(p.file, p.name, p.col, p.row) for p in job.photos] == [("photos/p01.heic", "p01", 0, 0),
                                                                    ("photos/p02.jpg", "p02", 1, 0)]
    assert job.place_by_markers


def test_photos_and_options_may_be_left_out(tmp_path):
    job = read(tmp_path, photos=[], options={})
    assert job.photos == [] and job.place_by_markers


@pytest.mark.parametrize("changes, words", [
    ({"schema": "blocwerk-scan-job/2"}, "not blocwerk-scan-job/1"),
    ({"scanId": ""}, "no scanId"),
    ({"model": {"id": "9c4a", "file": "model.json"}}, "no sha256"),
    ({"model": {"id": "9c4a", "file": "../model.json", "sha256": "x"}}, "plain relative"),
    ({"photos": [{"file": "/etc/p.jpg", "name": "p", "col": 0, "row": 0}]}, "plain relative"),
    ({"photos": [{"file": "C:\\p.jpg", "name": "p", "col": 0, "row": 0}]}, "not a relative path"),
    ({"photos": [{"file": "photos/p.jpg", "name": "q", "col": 0, "row": 0}]}, "the pipeline names it 'p'"),
    ({"photos": [{"file": "photos/p.jpg", "name": "p", "col": "0", "row": 0}]}, "needs file, name, col and row"),
    ({"photos": [{"file": "a/P.jpg", "name": "P", "col": 0, "row": 0},
                 {"file": "b/p.heic", "name": "p", "col": 1, "row": 0}]}, "two photos the same"),
    ({"photos": [{"file": "a/p.jpg", "name": "p", "col": 0, "row": 0},
                 {"file": "b/q.heic", "name": "q", "col": 0, "row": 0}]}, "two photos on one panel"),
])
def test_refuses(tmp_path, changes, words):
    with pytest.raises(fmt.JobError, match=words):
        read(tmp_path, **changes)


def test_refuses_what_is_no_json(tmp_path):
    path = tmp_path / "job.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(fmt.JobError, match="cannot be read"):
        fmt.read_job(path)


def test_result_doc_has_exactly_the_servers_fields(tmp_path):
    doc = fmt.result_doc(read(tmp_path), "scan-process 0.1.0 (abc1234)" + "x" * 300, [])
    assert set(doc) == {"schema", "jobId", "scanId", "model", "pipelineVersion", "files"}
    assert doc["schema"] == "blocwerk-scan-result/1"
    assert doc["model"] == {"id": "9c4a", "sha256": job_doc()["model"]["sha256"]}
    assert len(doc["pipelineVersion"]) == 200


def test_status_is_written_whole(tmp_path):
    fmt.write_json_atomic(tmp_path / fmt.STATUS_FILE, {"state": "running"})
    assert fmt.read_status(tmp_path) == {"state": "running"}
    assert [p.name for p in tmp_path.iterdir()] == [fmt.STATUS_FILE]
    (tmp_path / fmt.STATUS_FILE).write_text("{", encoding="utf-8")
    assert fmt.read_status(tmp_path) is None
    assert json.loads(json.dumps(fmt.read_status(tmp_path / "none"))) is None
