"""Background indexing jobs: POST/GET /documents/index-jobs, cancellation and recovery."""
import json
import os
import threading
import time

import pytest

import app.api.documents as documents_api
import app.services.index_jobs as index_jobs
import app.services.vector_store as vs

JOBS = "/api/v1/documents/index-jobs"
TEXT = "Photosynthesis converts light energy into chemical energy in chloroplasts."
OTHER = "Osmosis moves water across a membrane towards the higher solute concentration."


def queue(client, auth, *, name="bio.txt", content=TEXT.encode(), document_id="doc-1",
          course_id=1, visibility="course", **extra):
    data = {"document_id": document_id, "course_id": str(course_id), "owner_id": "10"}
    if visibility is not None:
        data["visibility"] = visibility
    data.update({k: str(v) for k, v in extra.items()})
    return client.post(JOBS, headers=auth, files={"file": (name, content, "text/plain")}, data=data)


def status(client, auth, job_id, course_id=1):
    return client.get(f"{JOBS}/{job_id}", headers=auth, params={"course_id": course_id})


def wait_done(client, auth, job_id, course_id=1, timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = status(client, auth, job_id, course_id).json()
        if body["status"] not in ("queued", "processing"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


@pytest.fixture
def gate(monkeypatch):
    """Hold background indexing inside the document lock until ``gate.open()``."""
    class Gate:
        entered = threading.Event()
        release = threading.Event()

        def open(self):
            self.release.set()

    g = Gate()
    real = documents_api.index_document

    def held(*args, **kwargs):
        g.entered.set()
        assert g.release.wait(10), "gate never opened"
        return real(*args, **kwargs)

    monkeypatch.setattr(documents_api, "index_document", held)
    yield g
    g.open()


def test_job_is_accepted_then_ready_with_the_index_response(client, auth):
    response = queue(client, auth)
    assert response.status_code == 202
    accepted = response.json()
    assert accepted["status"] in ("queued", "processing") and accepted["document_id"] == "doc-1"
    assert "sha256" not in accepted and "background" not in accepted

    done = wait_done(client, auth, accepted["job_id"])
    assert done["status"] == "ready" and done["stage"] == "done" and done["progress"] == 100
    assert done["result"] == {"document_id": "doc-1", "filename": "bio.txt", "course_id": 1,
                              "indexed_chunks": 1, "status": "ready", "suggestions": []}
    assert [r["metadata"]["document_id"] for r in vs.search_course("photosynthesis", 1, True, 5)] == ["doc-1"]


def test_job_status_is_scoped_to_its_course(client, auth):
    job_id = queue(client, auth).json()["job_id"]
    wait_done(client, auth, job_id)
    assert status(client, auth, job_id, course_id=2).status_code == 404
    assert status(client, auth, "0" * 32).status_code == 404
    assert status(client, auth, "../../runtime_config").status_code == 404


def test_job_endpoints_require_the_api_key(client):
    assert client.get(f"{JOBS}/{'0' * 32}", params={"course_id": 1}).status_code == 401
    assert client.post(JOBS, files={"file": ("a.txt", b"x")}, data={}).status_code == 401


def test_invalid_requests_are_rejected_before_queuing(client, auth):
    assert queue(client, auth, visibility="personal").status_code == 400
    assert queue(client, auth, name="a.exe").status_code == 415
    assert queue(client, auth, document_role="slides").status_code == 400
    assert not index_jobs._jobs


def test_parse_failure_is_reported_in_the_job(client, auth):
    job_id = queue(client, auth, content=b"   \n\t ").json()["job_id"]
    done = wait_done(client, auth, job_id)
    assert done["status"] == "failed" and done["error_code"] == 422


def test_embedding_failure_is_reported_without_internal_details(client, auth, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("provider said: secret-body")

    monkeypatch.setattr(documents_api, "index_document", boom)
    done = wait_done(client, auth, queue(client, auth).json()["job_id"])
    assert done["status"] == "failed" and done["error_code"] == 502
    assert "secret-body" not in done["error"]


def test_identical_content_reuses_the_active_job(client, auth, gate):
    first = queue(client, auth).json()["job_id"]
    assert gate.entered.wait(5)
    second = queue(client, auth).json()["job_id"]
    assert second == first
    gate.open()
    assert wait_done(client, auth, first)["status"] == "ready"


def test_newer_upload_cancels_the_running_job(client, auth, gate):
    old = queue(client, auth).json()["job_id"]
    assert gate.entered.wait(5)
    new = queue(client, auth, content=OTHER.encode()).json()["job_id"]
    assert new != old
    gate.open()
    assert wait_done(client, auth, old)["status"] == "cancelled"
    assert wait_done(client, auth, new)["status"] == "ready"
    rows = vs.search_course("water membrane solute", 1, True, 5)
    assert [r["text"] for r in rows] == [OTHER]


def test_delete_cancels_a_running_job_and_nothing_is_recreated(client, auth, gate):
    job_id = queue(client, auth).json()["job_id"]
    assert gate.entered.wait(5)
    deleted = {}
    worker = threading.Thread(target=lambda: deleted.update(
        response=client.delete("/api/v1/documents/doc-1", headers=auth, params={"course_id": 1})))
    worker.start()
    time.sleep(0.1)                              # the delete is now waiting for the document lock
    gate.open()
    worker.join(10)
    done = wait_done(client, auth, job_id)
    assert done["status"] == "cancelled" and done["error_code"] == 409
    assert deleted["response"].status_code == 404      # nothing had been written yet
    assert vs.search_course("photosynthesis", 1, True, 5) == []


def test_synchronous_indexing_is_cancelled_by_a_concurrent_delete(client, auth, gate):
    result = {}
    upload = threading.Thread(target=lambda: result.update(response=client.post(
        "/api/v1/documents/index", headers=auth, files={"file": ("bio.txt", TEXT.encode(), "text/plain")},
        data={"document_id": "doc-1", "course_id": "1", "owner_id": "10", "visibility": "course"})))
    upload.start()
    assert gate.entered.wait(5)
    remover = threading.Thread(target=lambda: client.delete(
        "/api/v1/documents/doc-1", headers=auth, params={"course_id": 1}))
    remover.start()
    time.sleep(0.1)
    gate.open()
    upload.join(10)
    remover.join(10)
    assert result["response"].status_code == 409
    assert vs.search_course("photosynthesis", 1, True, 5) == []


def test_full_queue_is_429(client, auth, gate, configure):
    configure(INDEXING_QUEUE_LIMIT="1")
    queue(client, auth, document_id="a")             # running (held by the gate)
    assert gate.entered.wait(5)
    assert queue(client, auth, document_id="b").status_code == 202    # waiting
    assert queue(client, auth, document_id="c").status_code == 429


def test_interrupted_jobs_are_marked_failed_at_startup(client, auth):
    index_jobs.JOB_ROOT.mkdir(parents=True)
    job_id = "a" * 32
    record = {"job_id": job_id, "document_id": "doc-1", "course_id": 1, "filename": "bio.txt",
              "sha256": "x", "background": True, "status": "processing", "stage": "embedding",
              "progress": 40, "error": None, "error_code": None, "result": None,
              "created_at": "2026-01-01T00:00:00+00:00", "updated_at": "2026-01-01T00:00:00+00:00"}
    (index_jobs.JOB_ROOT / f"{job_id}.json").write_text(json.dumps(record), encoding="utf-8")

    assert index_jobs.recover_interrupted() == 1
    body = status(client, auth, job_id).json()
    assert body["status"] == "failed" and body["stage"] == "interrupted" and body["error_code"] == 503


def test_finished_job_records_expire(client, auth, configure):
    configure(INDEX_JOB_TTL_HOURS="1")
    job_id = queue(client, auth).json()["job_id"]
    wait_done(client, auth, job_id)
    path = index_jobs.JOB_ROOT / f"{job_id}.json"
    old = time.time() - 2 * 3600
    os.utime(path, (old, old))
    assert index_jobs.cleanup_expired() == 1
    assert status(client, auth, job_id).status_code == 404
