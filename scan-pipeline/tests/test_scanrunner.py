"""A scan job against a fake server over real HTTP: from claim to delivered result, resumed downloads, failures, a
job taken away, the runner stopping, and the clean-up of work folders."""

import sys
import threading

import pytest

from fake_runner_server import JOB
from runner_fixture import SCAN, Api, run_job, setup, state
from scanpipe.scanrunner import job as runner_job, transfer


def test_a_job_from_claim_to_delivered_result(setup):
    fake = state()
    assert run_job(fake, setup) == "delivered"
    assert fake.results == [b"the result zip"]
    assert fake.fails == []
    assert {p["stage"] for p in fake.progress} >= {"download", "ortho"}
    ortho = next(p for p in fake.progress if p["stage"] == "ortho")
    assert ortho["fraction"] == pytest.approx(7 / 12) and ortho["detail"] == "stage 7 of 12"
    assert not (setup.root / f"scan-{SCAN.lower()}").exists()  # removed once delivered
    assert ("GET", f"/api/runners/jobs/{JOB}/scan/files/photos/p%2001.heic") in fake.calls



def test_files_arrive_whole_after_a_cut_connection(setup, monkeypatch):
    fake = state()
    fake.cut["video/seg0-000.mov"] = 40000
    seen = {}
    real = runner_job.pipeline

    def look(settings, work, halt):
        seen["video"] = (work / "scan" / "video" / "seg0-000.mov").read_bytes()
        seen["bundle"] = sorted(p.name for p in (work / "bundle").iterdir())
        return real(settings, work, halt)
    monkeypatch.setattr(runner_job, "pipeline", look)
    assert run_job(fake, setup) == "delivered"
    assert seen == {"video": bytes(range(256)) * 400, "bundle": ["job.json", "model.json"]}
    assert [r for r in fake.ranges if r[0] == "video/seg0-000.mov"] == [("video/seg0-000.mov", 0),
                                                                          ("video/seg0-000.mov", 40000)]



def test_a_file_that_does_not_match_its_hash_is_fetched_again(setup):
    fake = state()
    fake.corrupt["photos/p 01.heic"] = b"other"  # same size, other bytes
    assert run_job(fake, setup) == "delivered"
    assert [c for c in fake.calls if c[1].endswith("p%2001.heic")] == [("GET", f"/api/runners/jobs/{JOB}/scan/files/"
                                                                           "photos/p%2001.heic")] * 2



def test_a_failed_pipeline_fails_the_job_with_its_reason(setup, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "fail")
    fake = state()
    assert run_job(fake, setup) == "failed"
    assert fake.fails == [{"reason": "place: refused, size off by 3 %", "retryable": False}]
    assert fake.results == []
    assert not (setup.root / f"scan-{SCAN.lower()}").exists()  # no other try will use the files



def test_a_failure_another_try_may_fix_keeps_the_work(setup, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "retry")
    fake = state()
    assert run_job(fake, setup) == "failed"
    assert fake.fails == [{"reason": "ortho: out of memory", "retryable": True}]
    assert (setup.root / f"scan-{SCAN.lower()}" / "scan" / "manifest.json").exists()



@pytest.mark.parametrize("answers, outcome, kept", [([410], "over", False), ([404], "requeued", True)])
def test_a_job_taken_away_keeps_its_work_only_while_it_may_come_back(setup, monkeypatch, answers, outcome, kept):
    monkeypatch.setenv("STUB_SLEEP", "30")
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/progress"] = [200] * 3 + answers
    assert run_job(fake, setup) == outcome
    assert (setup.root / f"scan-{SCAN.lower()}").exists() is kept and fake.fails == []



def test_a_server_that_stays_away_is_reported_unreachable(setup):
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/scan"] = [503] * transfer.TRIES
    assert run_job(fake, setup) == "failed"
    assert fake.fails == [{"reason": "scan listing: gave up after 8 tries", "unreachable": True}]



def test_a_stop_that_meets_the_pipelines_own_end_is_a_shutdown(tmp_path, monkeypatch):
    """SIGTERM to the whole service ends the child too: its exit must not be read as the job failing."""
    stub = tmp_path / "quick.py"
    stub.write_text("import time, sys; time.sleep(0.1); sys.exit(1)", encoding="utf-8")

    class Halt:
        set_ = False

        def is_set(self):
            return self.set_

        def wait(self, seconds):
            import time
            time.sleep(0.4)  # the child ends meanwhile, and the stop arrives with it
            self.set_ = True
            return True
    settings = runner_job.Settings(root=tmp_path, colmap_image="img", pipeline=(sys.executable, str(stub)))
    assert runner_job.pipeline(settings, tmp_path, Halt()) is None



def test_a_job_taken_away_stops_the_pipeline_and_reports_nothing(setup, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "30")
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/progress"] = [200] * 3 + [410]
    assert run_job(fake, setup) == "over"
    assert fake.fails == [] and fake.results == []



def test_a_stopping_runner_hands_the_job_back(setup, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "30")
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    fake = state()
    assert run_job(fake, setup, stop) == "stopped"
    assert fake.fails == [{"reason": "the runner is stopping", "shutdown": True, "checkpointStep": 0}]



def test_a_refused_result_is_not_sent_again(setup):
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/result"] = [422]
    assert run_job(fake, setup) == "rejected"
    assert fake.fails[0]["retryable"] is False and "refused the result" in fake.fails[0]["reason"]



def test_an_upload_that_meets_a_busy_server_is_sent_again(setup):
    fake = state()
    fake.answers[f"/api/runners/jobs/{JOB}/result"] = [503, 429]
    assert run_job(fake, setup) == "delivered"
    assert fake.results == [b"the result zip"]



def test_a_bundle_with_other_files_is_refused(setup):
    fake = state()
    fake.bundle = __import__("fake_runner_server").zipped({"job.json": b"{}", "model.json": b"{}", "x.sh": b""})
    assert run_job(fake, setup) == "failed"
    assert fake.fails[0]["retryable"] is False and "x.sh" in fake.fails[0]["reason"]



@pytest.mark.parametrize("honour", [True, False])
def test_a_part_goes_on_or_starts_over_as_the_server_answers(tmp_path, honour):
    from fake_runner_server import sha
    data = bytes(range(256)) * 10
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(data[:1000])
    api = Api(data, honour)
    assert transfer.download.fetch(api, "/x", dest, len(data), sha(data))
    assert dest.read_bytes() == data and api.asked == [1000]
    assert not transfer.download.fetch(api, "/x", dest, len(data), sha(data))  # whole: not fetched again
    assert api.asked == [1000]



@pytest.mark.parametrize("listing, words", [
    ({"files": "x"}, "has no file list"),
    ({"files": [{"name": "a"}], "manifestBytes": 2, "manifestSha256": "0" * 64}, "lists a without"),
])
def test_a_listing_the_server_got_wrong_is_not_retried(setup, listing, words):
    fake = state()
    fake.listing_override = listing
    assert run_job(fake, setup) == "failed"
    assert fake.fails[0]["retryable"] is False and words in fake.fails[0]["reason"]
    assert not (setup.root / f"scan-{SCAN.lower()}").exists()


def test_a_runner_bug_is_retried_and_keeps_the_work(setup, monkeypatch):
    monkeypatch.setattr(runner_job.transfer, "scan_files", lambda *a: {}["missing"])  # a KeyError of our own
    fake = state()
    assert run_job(fake, setup) == "failed"
    assert fake.fails[0]["retryable"] is True and fake.fails[0]["reason"].startswith("runner: ")
    assert (setup.root / f"scan-{SCAN.lower()}" / "bundle" / "job.json").exists()
