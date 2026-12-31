"""DELETE /api/v1/courses/{course_id}/data: everything of one course goes, other courses stay."""
import json
import threading

import pytest
from chromadb import errors as chroma_errors

import app.api.courses as courses_api
import app.api.documents as documents_api
import app.ingestion.document_images as document_images
import app.ingestion.index_jobs as index_jobs
import app.retrieval.vector_store as vs
from app.common import temp_files
from app.tools import exam_blueprint as eb
from helpers import index_text
from support.jobs import JOBS, wait_done

TEXT = "Photosynthesis converts light energy into chemical energy in chloroplasts."


def url(course_id) -> str:
    return f"/api/v1/courses/{course_id}/data"


def delete(client, auth, course_id, *document_ids):
    return client.delete(url(course_id), headers=auth, params={"document_id": list(document_ids)})


def paper() -> eb.ExamBlueprint:
    return eb.ExamBlueprint.model_validate({
        "sections": [{"title": "Section A", "instructions": "Answer ALL questions.", "question_type": "mcq",
                      "question_count": 20, "marks_per_question": 1}],
        "duration_minutes": None, "total_marks": None, "general_instructions": [],
        "difficulty": {"easy": 30, "medium": 50, "hard": 20}})


def add_images(course_id: int, document_id: str, count: int = 2) -> None:
    """A stored figure folder (PNG files + manifest) and its image search records."""
    folder = document_images._folder(course_id, document_id)
    folder.mkdir(parents=True)
    ids = [f"{course_id:04d}{document_id[:4]:<4}{i:024d}".replace(" ", "0")[:32] for i in range(count)]
    for image_id in ids:
        (folder / f"{image_id}.png").write_bytes(b"\x89PNG fake")
    (folder / "manifest.json").write_text(json.dumps({
        "version": document_images.MANIFEST_VERSION, "course_id": course_id, "document_id": document_id,
        "images": [{"image_id": image_id} for image_id in ids]}), encoding="utf-8")
    vs.index_image_records(document_id, f"{document_id}.pdf", course_id, 10, [
        {"image_id": image_id, "text": "a diagram of the Calvin cycle", "keywords": "calvin",
         "page": 1, "heading": "", "classification": "educational", "image_type": "diagram"}
        for image_id in ids])


def seed(course_id: int) -> dict:
    """Two documents (one with figures), a past paper, a generated file and a job record."""
    index_text(f"notes-{course_id}", TEXT, course_id=course_id)
    index_text(f"slides-{course_id}", TEXT + " Slides.", course_id=course_id)
    add_images(course_id, f"slides-{course_id}")
    eb.save_blueprint(course_id, f"paper-{course_id}", "past.pdf", f"sha-{course_id}", paper())
    stored = temp_files.store(b"%PDF-1.4", course_id=course_id, user_id=7, filename="notes", ttl_seconds=600)
    job, _ = index_jobs.create(f"notes-{course_id}", course_id, "notes.txt", f"job-{course_id}", background=True)
    return {"file_id": stored.file_id, "job_id": job["job_id"]}


def course_state(course_id: int) -> dict:
    """What every store still holds for a course."""
    where = {"course_id": int(course_id)}
    return {
        "chunks": len(vs.get_collection().get(where=where, include=[])["ids"]),
        "image_records": len(vs.get_image_collection().get(where=where, include=[])["ids"]),
        "image_folders": sum(1 for p in document_images.IMAGE_ROOT.glob("*")
                             if (p / "manifest.json").is_file()
                             and json.loads((p / "manifest.json").read_text())["course_id"] == course_id),
        "blueprints": len(eb.course_document_ids(course_id)),
        "jobs": len(index_jobs.course_document_ids(course_id)),
        "generated": sum(1 for p in temp_files.GENERATED_DIR.glob("*.json")
                         if json.loads(p.read_text())["course_id"] == course_id),
    }


# --------------------------------------------------------------------------- 1. everything goes
def test_everything_of_the_course_goes_and_other_courses_stay(client, auth):
    seed(1)
    other = seed(2)
    before_other = course_state(2)

    response = delete(client, auth, 1, "notes-1", "slides-1", "paper-1")
    assert response.status_code == 200
    assert response.json() == {
        "course_id": 1, "status": "deleted", "deleted_documents": 3, "deleted_chunks": 2,
        "deleted_image_records": 2, "deleted_images": 2, "deleted_blueprints": 1,
        "cancelled_jobs": 1, "deleted_job_records": 1, "deleted_generated_files": 1}
    assert course_state(1) == {"chunks": 0, "image_records": 0, "image_folders": 0, "blueprints": 0,
                               "jobs": 0, "generated": 0}
    assert course_state(2) == before_other                       # untouched
    assert temp_files.open_for(other["file_id"], course_id=2, user_id=7)[0].is_file()
    assert not index_jobs.stopper(other["job_id"])()             # course 2's job was not cancelled
    index_jobs.finish(other["job_id"])


# --------------------------------------------------------------------------- 2. older collections
def test_chunks_in_older_embedding_collections_are_deleted(client, auth, configure):
    configure(EMBEDDING_MODEL="model-x")
    index_text("old-doc", TEXT, course_id=1)
    add_images(1, "old-doc", count=1)
    old_text, old_images = vs._collection_name, vs.get_image_collection().name
    try:
        configure(EMBEDDING_MODEL="model-y")
        index_text("new-doc", TEXT, course_id=1)
        assert vs._collection_name != old_text                    # really a second collection

        body = delete(client, auth, 1).json()
        assert body["deleted_chunks"] == 2 and body["deleted_image_records"] == 1
        for name in (old_text, old_images, vs._collection_name, vs.get_image_collection().name):
            assert vs._client.get_collection(name).get(where={"course_id": 1}, include=[])["ids"] == []
    finally:
        for name in (old_text, old_images):
            vs._client.delete_collection(name)


# --------------------------------------------------------------------------- 3. orphans
def test_documents_moodle_does_not_know_are_deleted_too(client, auth):
    index_text("orphan", TEXT, course_id=1)
    eb.save_blueprint(1, "orphan-paper", "past.pdf", "sha", paper())
    body = delete(client, auth, 1, "some-other-id").json()
    assert body["deleted_chunks"] == 1 and body["deleted_blueprints"] == 1
    assert body["deleted_documents"] == 2
    assert course_state(1)["chunks"] == 0 and course_state(1)["blueprints"] == 0


# --------------------------------------------------------------------------- 4. idempotent
def test_unknown_course_and_second_delete_return_zeros(client, auth):
    zeros = {"course_id": 99, "status": "deleted", "deleted_documents": 0, "deleted_chunks": 0,
             "deleted_image_records": 0, "deleted_images": 0, "deleted_blueprints": 0, "cancelled_jobs": 0,
             "deleted_job_records": 0, "deleted_generated_files": 0}
    assert delete(client, auth, 99).json() == zeros
    seed(1)
    assert delete(client, auth, 1).json()["deleted_chunks"] == 2
    second = delete(client, auth, 1)
    assert second.status_code == 200 and second.json()["deleted_chunks"] == 0


# --------------------------------------------------------------------------- 5. running job
def test_a_running_job_is_cancelled_and_recreates_nothing(client, auth, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real = documents_api.index_document

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(10), "gate never opened"
        return real(*args, **kwargs)

    monkeypatch.setattr(documents_api, "index_document", held)
    job_id = client.post(JOBS, headers=auth, files={"file": ("bio.txt", TEXT.encode(), "text/plain")},
                         data={"document_id": "doc-1", "course_id": "1", "owner_id": "10",
                               "visibility": "course"}).json()["job_id"]
    assert entered.wait(10)                                      # the job holds the document lock
    result = {}
    worker = threading.Thread(target=lambda: result.update(response=delete(client, auth, 1, "doc-1")))
    worker.start()
    worker.join(0.3)
    assert worker.is_alive()                                     # the delete waits for the lock
    release.set()
    worker.join(15)
    assert result["response"].status_code == 200 and result["response"].json()["cancelled_jobs"] == 1
    for _ in range(100):                                         # let the cancelled run wind down
        if not index_jobs.active_runs("doc-1") and job_id not in index_jobs._cancel:
            break
        threading.Event().wait(0.05)
    assert course_state(1)["chunks"] == 0 and course_state(1)["jobs"] == 0
    assert client.get(f"{JOBS}/{job_id}", headers=auth, params={"course_id": 1}).status_code == 404


# --------------------------------------------------------------------------- 6. errors
def test_vector_store_failure_keeps_its_code(client, auth, monkeypatch):
    def broken(course_id):
        raise chroma_errors.InternalError("Nothing found on disk secret-path")

    monkeypatch.setattr(vs, "delete_course", broken)
    response = delete(client, auth, 1)
    body = response.json()
    assert response.status_code == 500 and body["code"] == "B0508-500" and body["request_id"]
    assert "secret-path" not in response.text and "try again" in body["detail"]


def test_unexpected_failure_is_b0905(client, auth, monkeypatch):
    def broken(course_id):
        raise RuntimeError("boom secret")

    monkeypatch.setattr(temp_files, "delete_course_files", broken)
    body = delete(client, auth, 1).json()
    assert body["code"] == "B0905-500" and body["display"] == "Backend returned error code B0905-500"
    assert "secret" not in json.dumps(body)


def test_without_api_key_is_401(client):
    response = client.delete(url(1))
    assert response.status_code == 401 and response.json()["code"] == "B0002-401"


# --------------------------------------------------------------------------- 7. validation
@pytest.mark.parametrize("course_id", ["0", "-3", "abc"])
def test_invalid_course_id_is_422(client, auth, course_id):
    response = client.delete(url(course_id), headers=auth)
    assert response.status_code == 422 and response.json()["code"] == "B0201-422"
