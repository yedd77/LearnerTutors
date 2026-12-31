"""Course endpoints: delete everything the backend stores for one course.

Moodle calls ``DELETE /courses/{course_id}/data`` from the course's "Delete
LearnerTutors data" action, before it deletes its own records. The course id is
the only scope: a record is removed only when it names this course.
"""
import logging
import time
from contextlib import ExitStack
from typing import Annotated

from fastapi import APIRouter, Path, Query

from app.common import errors, temp_files
from app.common.errors import AppError
from app.ingestion import document_images, index_jobs
from app.retrieval import figure_relevance, keyword_index, vector_store
from app.schemas import CourseDataDeleteResponse
from app.security import RequireApiKey
from app.tools import exam_blueprint as blueprints

router = APIRouter(prefix="/courses", tags=["courses"], dependencies=[RequireApiKey])
logger = logging.getLogger(__name__)

FAILED_MESSAGE = ("Deleting this course's LearnerTutors data did not finish. "
                  "Data already deleted stays deleted; try again.")


@router.delete("/{course_id}/data", response_model=CourseDataDeleteResponse)
def delete_course_data(
    course_id: Annotated[int, Path(gt=0)],
    document_id: Annotated[list[str] | None, Query(max_length=500)] = None,
) -> CourseDataDeleteResponse:
    """Delete every chunk, image, past-paper structure, job record and generated file of a course.

    ``document_id`` (repeatable) lists the ids Moodle knows; they are deleted as
    well as everything else found for the course, so orphans go too. Indexing of
    the course is cancelled first, and each document's lock is held while its data
    is deleted, so a run already writing cannot re-create chunks afterwards.

    Idempotent: a course with nothing stored returns 200 with zeros. If a step
    fails, the steps before it stay done; the error carries B0905, or the
    vector store's B05xx code.

    /explain illustrations are not linked to a course and expire on their own
    (``IMAGE_TTL_SECONDS``).
    """
    started = time.perf_counter()
    known = {str(i) for i in (document_id or []) if str(i).strip()}
    logger.info("course.delete.start course=%s known_documents=%s", course_id, len(known))
    result = CourseDataDeleteResponse(course_id=course_id)
    removed_ids: set[str] = set()
    step = "cancel_jobs"
    try:
        result.cancelled_jobs = index_jobs.cancel_course(course_id)

        step = "find_documents"
        documents = (known | vector_store.course_document_ids(course_id)
                     | blueprints.course_document_ids(course_id) | index_jobs.course_document_ids(course_id))

        # Sorted, so two deletes of overlapping courses take the locks in the same order.
        with ExitStack() as locks:
            for document in sorted(documents):
                locks.enter_context(index_jobs.document_lock(document))
            step = "vectors"
            vectors = vector_store.delete_course(course_id)
            result.deleted_chunks = vectors["chunks"]
            result.deleted_image_records = vectors["image_records"]
            removed_ids |= vectors["document_ids"]

            step = "images"
            images = document_images.delete_course_images(course_id, documents)
            result.deleted_images = images["images"]
            removed_ids |= images["document_ids"]

            step = "blueprints"
            papers = blueprints.delete_course_blueprints(course_id)
            result.deleted_blueprints = len(papers)
            removed_ids |= papers

        step = "job_records"
        # Jobs queued while the locks were held are cancelled too.
        result.cancelled_jobs += index_jobs.cancel_course(course_id)
        result.deleted_job_records = index_jobs.delete_course_records(course_id)

        step = "generated_files"
        result.deleted_generated_files = temp_files.delete_course_files(course_id)

        step = "caches"
        keyword_index.invalidate_course(course_id)
        # Figure judgements are cached under a hashed key, so they cannot be matched by course.
        figure_relevance.clear_cache()
    except Exception as exc:
        result.deleted_documents = len(removed_ids)
        logger.exception("course.delete.partial course=%s step=%s done=%s", course_id, step,
                         result.model_dump(exclude={"course_id", "status"}))
        code = errors.code_for_exception(exc, "B0905", store_default="B0504")
        raise AppError(code, FAILED_MESSAGE) from exc

    result.deleted_documents = len(removed_ids)
    logger.info("course.delete.done course=%s %s duration_ms=%.2f", course_id,
                " ".join(f"{k}={v}" for k, v in result.model_dump(exclude={"course_id", "status"}).items()),
                (time.perf_counter() - started) * 1000)
    return result
