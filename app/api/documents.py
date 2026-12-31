"""Document endpoints: index uploads, generate suggestions, delete, toggle retrieval.

Moodle is the only caller (authenticated with X-RAG-API-Key). Only course-wide
documents are supported; see DECISION-003 in conductor/decision-log.md.
"""
import json
import logging
import time
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.common import errors
from app.common.errors import AppError

from app.config import get_settings
from app.schemas import DeleteResponse, ExamBlueprintSummary, IndexJobResponse, IndexResponse
from app.security import RequireApiKey
from app.api import document_images as images_api
from app.providers import api_usage
from app.ingestion import document_images, figure_recovery, image_descriptions
from app.tools import exam_blueprint as blueprints
from app.ingestion import index_jobs
from app.ingestion.chunker import chunk_sections
from app.ingestion.document_parser import (
    SUPPORTED_EXTENSIONS,
    DocumentParseError,
    extract_document,
    extract_sections,
)
from app.tools.suggestion_generator import (
    generate_document_suggestions,
    generate_one_document_suggestion,
)
from app.providers.llm_provider import ProviderError
from app.retrieval.vector_store import (
    DocumentCourseConflictError,
    delete_document,
    delete_image_records,
    document_course,
    index_document,
    index_image_records,
    set_document_retrieval,
)

router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[RequireApiKey])
logger = logging.getLogger(__name__)


def _upload_filename(file: UploadFile) -> str:
    """Return the uploaded file's base name, dropping any client-supplied directories."""
    return Path(file.filename or "upload").name


def _read_upload(file: UploadFile, filename: str) -> bytes:
    """Validate an upload's type and size, then return its bytes.

    Raises 415 for unsupported extensions, 400 for a malformed Content-Length or
    an empty file, and 413 when the file is larger than ``MAX_UPLOAD_MB``. Never
    reads more than the limit plus one byte, so oversized uploads are rejected
    without loading them fully into memory.
    """
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AppError("B0301", "Unsupported file type.")

    max_mb = get_settings().max_upload_mb
    max_bytes = max_mb * 1024 * 1024
    # Reject early when the client declares an oversized part.
    content_length = file.headers.get("content-length")
    if content_length:
        try:
            declared_size = int(content_length)
        except ValueError as exc:
            raise AppError("B0302", "Invalid Content-Length header.") from exc
        if declared_size > max_bytes:
            raise AppError("B0303", f"File exceeds {max_mb} MB.")

    content = file.file.read(max_bytes + 1)
    file.file.close()
    if len(content) > max_bytes:
        raise AppError("B0303", f"File exceeds {max_mb} MB.")
    if not content:
        raise AppError("B0304", "Uploaded file is empty.")
    return content


@router.post("/index", response_model=IndexResponse, status_code=201)
def index_upload(
    file: Annotated[UploadFile, File()],
    document_id: Annotated[str, Form(min_length=1, max_length=100)],
    course_id: Annotated[int, Form(gt=0)],
    owner_id: Annotated[int, Form(gt=0)],
    visibility: Annotated[str | None, Form()] = None,
    retrieval_enabled: Annotated[bool, Form()] = True,
    generate_suggestions: Annotated[bool, Form()] = False,
    document_role: Annotated[str | None, Form(max_length=40)] = None,
):
    """Parse, chunk, embed and store one course document, replacing any earlier version.

    Optionally generates three starter-question suggestions afterwards; a
    suggestion failure is logged but never fails the indexing request.
    ``document_role="past_exam"`` stores only the paper's structure for /exam
    instead (see ``_index_past_exam``); omitted or ``"course_material"`` is the
    normal path.
    Errors: 400 (visibility/role/empty), 409 (document_id belongs to another course,
    or the run was cancelled by a delete or a newer upload of the document),
    413 (size or chunk limit), 415 (type), 422 (unparseable or not an exam paper),
    502 (embedding/store/analysis).

    The request waits for the whole pipeline. ``POST /documents/index-jobs``
    runs the same pipeline in the background instead.
    """
    role = _index_role(visibility, document_role)
    started = time.perf_counter()
    filename = _upload_filename(file)
    logger.info(
        "document.index.start document=%s course=%s filename=%s visibility=%s role=%s",
        document_id, course_id, filename, visibility, role,
    )
    content = _read_upload(file, filename)
    _check_document_course(document_id, course_id)
    run, _ = index_jobs.create(document_id, course_id, filename, blueprints.content_hash(content),
                               background=False)
    try:
        return _run_index(run["job_id"], document_id, course_id, owner_id, filename, content,
                          retrieval_enabled, generate_suggestions, role, started)
    except index_jobs.IndexCancelled as exc:
        logger.info("document.index.cancelled document=%s course=%s", document_id, course_id)
        raise AppError("B0403", CANCELLED_MESSAGE) from exc
    finally:
        index_jobs.finish(run["job_id"])


CANCELLED_MESSAGE = "Indexing was cancelled because the document was deleted or replaced by a newer upload."


def _index_role(visibility: str | None, document_role: str | None) -> str:
    """Validate visibility and role (400 otherwise); return the role."""
    # Personal (student-owned) uploads were removed. Require an explicit course
    # visibility: an omitted value used to mean "personal", so silently treating
    # it as course-wide could expose a student's file to the whole course.
    if visibility != "course":
        raise AppError(
            "B0305",
            "Personal document uploads are not supported; visibility must be 'course'.",
        )
    role = document_role or blueprints.COURSE_MATERIAL_ROLE
    if role not in blueprints.DOCUMENT_ROLES:
        raise AppError("B0305", "document_role must be 'course_material' or 'past_exam'.")
    return role


def _check_document_course(document_id: str, course_id: int) -> None:
    """409 when ``document_id`` is already a past paper of another course."""
    other_course = blueprints.document_course(document_id)
    if other_course is not None and other_course != course_id:
        raise AppError("B0406", f"Document '{document_id}' belongs to another course.")


@router.post("/index-jobs", response_model=IndexJobResponse, status_code=202)
def queue_index_job(
    file: Annotated[UploadFile, File()],
    document_id: Annotated[str, Form(min_length=1, max_length=100)],
    course_id: Annotated[int, Form(gt=0)],
    owner_id: Annotated[int, Form(gt=0)],
    visibility: Annotated[str | None, Form()] = None,
    retrieval_enabled: Annotated[bool, Form()] = True,
    generate_suggestions: Annotated[bool, Form()] = False,
    document_role: Annotated[str | None, Form(max_length=40)] = None,
):
    """Queue the ``POST /documents/index`` pipeline and return 202 with the job at once.

    Same form fields as ``/documents/index``. The request is validated before
    queuing (400, 409, 413, 415 as there); parse, embedding and analysis errors
    are reported in the job (``status="failed"``, ``error``, ``error_code``).
    Identical content for a document with an active job returns that job.
    A newer upload or a delete of the document cancels its running job.
    429 when ``INDEXING_QUEUE_LIMIT`` jobs are already waiting.
    """
    role = _index_role(visibility, document_role)
    filename = _upload_filename(file)
    content = _read_upload(file, filename)
    _check_document_course(document_id, course_id)
    try:
        record, created = index_jobs.create(document_id, course_id, filename,
                                            blueprints.content_hash(content), background=True)
    except index_jobs.JobQueueFull as exc:
        raise AppError("B0401", "The indexing queue is full. Try again in a few minutes.") from exc
    logger.info("document.index_job.%s job=%s document=%s course=%s filename=%s role=%s",
                "queued" if created else "reused", record["job_id"], document_id, course_id, filename, role)
    if created:
        job_id = record["job_id"]
        index_jobs.submit(job_id, lambda: _background_index(
            job_id, document_id, course_id, owner_id, filename, content, retrieval_enabled,
            generate_suggestions, role))
    return IndexJobResponse(**record)


@router.get("/index-jobs/{job_id}", response_model=IndexJobResponse)
def index_job_status(job_id: str, course_id: Annotated[int, Query(gt=0)]):
    """Status, stage and progress of a background indexing job (404 if unknown in this course).

    ``result`` holds the ``/documents/index`` response once ``status="ready"``.
    """
    record = index_jobs.get(job_id, course_id)
    if record is None:
        raise AppError("B0402", "Indexing job not found in this course.")
    return IndexJobResponse(**record)


def _background_index(job_id: str, document_id: str, course_id: int, owner_id: int, filename: str,
                      content: bytes, retrieval_enabled: bool, generate_suggestions: bool,
                      role: str) -> None:
    """Run one queued job and record its outcome. Never raises.

    The job is ready as soon as the text is searchable. Describing the figures
    (the slow vision requests) continues afterwards as an image-refresh job, so
    students can use the document before it finishes.
    """
    started = time.perf_counter()
    ready = False
    try:
        index_jobs.check(job_id)
        index_jobs.update(job_id, status=index_jobs.PROCESSING, stage="starting", progress=5)
        result = _run_index(job_id, document_id, course_id, owner_id, filename, content,
                            retrieval_enabled, generate_suggestions, role, started, defer_images=True)
    except index_jobs.IndexCancelled:
        logger.info("document.index_job.cancelled job=%s document=%s", job_id, document_id)
        index_jobs.update(job_id, status=index_jobs.CANCELLED, stage="cancelled",
                          error=CANCELLED_MESSAGE, error_code=409, code=errors.full_code("B0403", 409))
    except HTTPException as exc:
        # These details are the same safe messages the synchronous endpoint returns.
        code = exc.code if isinstance(exc, AppError) else errors.UNCLASSIFIED
        logger.info("document.index_job.failed job=%s document=%s code=%s", job_id, document_id,
                    errors.full_code(code, exc.status_code))
        index_jobs.update(job_id, status=index_jobs.FAILED, stage="failed",
                          error=str(exc.detail), error_code=exc.status_code,
                          code=errors.full_code(code, exc.status_code))
    except Exception as exc:
        logger.exception("document.index_job.error job=%s document=%s", job_id, document_id)
        code = errors.code_for_exception(exc, "B0499", store_default="B0503")
        status = errors.status_for(code)        # what the synchronous endpoint returns for it
        index_jobs.update(job_id, status=index_jobs.FAILED, stage="failed",
                          error="Indexing failed. Check the backend logs for details.", error_code=status,
                          code=errors.full_code(code, status))
    else:
        index_jobs.update(job_id, status=index_jobs.READY, stage="done", progress=100,
                          result=result.model_dump(mode="json"))
        ready = True
    finally:
        index_jobs.finish(job_id)
    if ready and role != blueprints.PAST_EXAM_ROLE:
        _queue_deferred_analysis(document_id, course_id)


def _queue_deferred_analysis(document_id: str, course_id: int) -> None:
    """Queue the image refresh that describes the figures left pending by a text-first index.

    Nothing is queued without a vision model or without pending figures. If the queue is
    full the figures stay pending (never searched); ``POST /document-images/refresh`` retries.
    """
    try:
        selection = image_descriptions.vision_selection()
        data = document_images.read_manifest(course_id, document_id)
        if selection is None or not data or not any(
                entry.get("vision_status") == "pending" for entry in data.get("images", [])):
            return
        marker = "image-refresh:" + image_descriptions.vision_id(selection)
        record, created = index_jobs.create(document_id, course_id, "images", marker, background=True)
        if created:
            index_jobs.submit(record["job_id"], lambda: images_api._background_refresh(
                record["job_id"], course_id, document_id))
        logger.info("document.index_job.images_queued document=%s job=%s created=%s",
                    document_id, record["job_id"], created)
    except index_jobs.JobQueueFull:
        logger.warning("document.index_job.images_not_queued document=%s reason=queue_full", document_id)
    except Exception:
        logger.exception("document.index_job.images_queue_error document=%s", document_id)


def _prepare_images(job_id: str, document_id: str, course_id: int, filename: str, content: bytes,
                    sections: list[dict], chunks: list[dict], skipped: list[dict],
                    stage, analyse: bool = True) -> document_images.StagedImages | None:
    """Recover figures, filter/stage the document's images and analyse them. Never raises
    (except IndexCancelled); returns None when the images could not be staged.

    ``chunks`` gets the anchors of recovered figures (its text is unchanged).
    ``analyse=False`` (text-first indexing) only reuses earlier analyses; the other figures
    stay pending for the image-refresh job that follows. Figure recovery still runs here,
    because the refresh job can only work on figures that are already stored.
    """
    should_stop = index_jobs.stopper(job_id)
    recovery: dict[str, int] = {}
    if image_descriptions.vision_selection() is not None:
        try:
            stage("finding figures", 12)
            recovery = figure_recovery.recover_figures(filename, content, sections, skipped, should_stop)
            if recovery.get("added"):
                chunks[:] = chunk_sections(sections)          # same text, new image anchors
        except Exception:
            logger.exception("document.figure_recovery.error document=%s", document_id)
    index_jobs.check(job_id)
    try:
        staged = document_images.stage_images(course_id, document_id, sections, chunks, skipped)
    except Exception:
        logger.exception("document.images.stage_error document=%s", document_id)
        return None
    # The pictures' bytes are on disk now; drop them from memory.
    for section in sections:
        for image in section.get("images") or []:
            image.pop("data", None)
    staged.metrics.update({f"recovery_pages_{k}": v for k, v in recovery.items() if k != "added"})
    if staged.entries:
        stage("describing" if analyse else "preparing images", 15)
        try:
            stats = image_descriptions.analyse_entries(
                document_id, staged.entries, staged.png,
                previous=image_descriptions.previous_analyses(course_id, document_id),
                should_stop=should_stop,
                shared=document_images.course_analyses(course_id, document_id),
                analyse=analyse)
            staged.metrics.update({"vision_sent": stats["sent"], "descriptions_reused": stats["reused"],
                                   "descriptions_reused_other_document": stats["reused_other_document"],
                                   "vision_failed": stats["failed"], "vision_pending": stats["pending"],
                                   "vision_calls": stats["calls"], "context_expanded": stats["expanded"],
                                   "retained": stats["retained"], "discarded": stats["discarded"],
                                   "retention_pending": stats["retention_pending"],
                                   "retention_failed": stats["retention_failed"]})
        except Exception:
            logger.exception("document.image_analysis.failed document=%s", document_id)
    for entry in staged.entries:
        logger.info("document.image document=%s image=%s page=%s method=%s size=%sx%s vision=%s "
                    "classification=%s", document_id, entry["image_id"], entry.get("page"),
                    entry.get("method"), entry.get("width"), entry.get("height"),
                    entry.get("vision_status"), entry.get("classification", "-"))
    for skip in staged.skipped:
        logger.info("document.image.skipped document=%s page=%s method=%s reason=%s count=%s", document_id,
                    skip.get("page"), skip.get("method"), skip.get("reason"), skip.get("count", 1))
    logger.info("document.images.metrics document=%s %s", document_id,
                " ".join(f"{k}={v}" for k, v in sorted(staged.metrics.items())))
    metrics = staged.metrics
    api_usage.set_extra(
        images_discovered=metrics.get("discovered", 0), images_processed=metrics.get("vision_sent", 0),
        images_retained=metrics.get("retained", 0), images_discarded=metrics.get("discarded", 0),
        images_skipped=max(0, metrics.get("discovered", 0) - metrics.get("kept", 0)))
    return staged


def _commit_images(staged: document_images.StagedImages | None, document_id: str, filename: str,
                   course_id: int, owner_id: int, retrieval_enabled: bool) -> None:
    """Index the staged images' search records and make them the document's images.

    A failure leaves the document without images (never half of them) and is logged.
    """
    if staged is None:
        _drop_images(course_id, document_id)
        return
    try:
        records = image_descriptions.search_records(staged.entries)
        indexed = index_image_records(document_id, filename, course_id, owner_id, records,
                                      retrieval_enabled=retrieval_enabled)
        stored = document_images.commit_images(staged)
        logger.info("document.images.finish document=%s images=%s indexed=%s skipped=%s",
                    document_id, stored, indexed, len(staged.skipped))
    except Exception:
        logger.exception("document.images.error document=%s", document_id)
        _drop_images(course_id, document_id)


def _drop_images(course_id: int, document_id: str) -> None:
    """Remove a document's stored images and image-index records (errors logged)."""
    document_images.delete_document_images(course_id, document_id)
    try:
        delete_image_records(document_id, course_id)
    except Exception:
        logger.exception("document.images.delete_records_error document=%s", document_id)


def _run_index(job_id: str, document_id: str, course_id: int, owner_id: int, filename: str,
               content: bytes, retrieval_enabled: bool, generate_suggestions: bool, role: str,
               started: float, defer_images: bool = False) -> IndexResponse:
    """``_run_index_impl`` with its API usage counted and logged when it ends (also on failure)."""
    with api_usage.track("index", document_id, filename) as usage:
        usage.extra["job_id"] = job_id
        return _run_index_impl(job_id, document_id, course_id, owner_id, filename, content,
                               retrieval_enabled, generate_suggestions, role, started, defer_images)


def _run_index_impl(job_id: str, document_id: str, course_id: int, owner_id: int, filename: str,
                    content: bytes, retrieval_enabled: bool, generate_suggestions: bool, role: str,
                    started: float, defer_images: bool = False) -> IndexResponse:
    """The indexing pipeline shared by the synchronous and background endpoints.

    ``defer_images`` (background jobs): figures are stored and the text is indexed
    before any vision request; the figures are described afterwards (see
    ``_queue_deferred_analysis``). The synchronous endpoint analyses them first.

    Raises HTTPException for client-visible failures and IndexCancelled when
    the run was cancelled. Stage and progress go to the run's job record.
    Writes happen under the document's lock, after a final cancel check.
    """
    s = get_settings()
    if role == blueprints.PAST_EXAM_ROLE:
        return _index_past_exam(job_id, document_id, course_id, filename, content, retrieval_enabled,
                                started)

    def stage(name: str, progress: int) -> None:
        index_jobs.update(job_id, stage=name, progress=progress)

    stage("extracting", 10)
    parse_started = time.perf_counter()
    try:
        with api_usage.stage("extract"):
            sections, skipped_images = extract_document(filename, content)
            chunks = chunk_sections(sections)
        logger.info(
            "document.parse.finish document=%s sections=%s chunks=%s duration_ms=%.2f",
            document_id, len(sections), len(chunks),
            (time.perf_counter() - parse_started) * 1000,
        )
    except DocumentParseError as exc:
        logger.warning("document.parse.error document=%s filename=%s error=%s", document_id, filename, exc)
        raise AppError(exc.app_code, str(exc)) from exc

    if len(chunks) > s.max_chunks:
        raise AppError("B0309", f"File produces more than {s.max_chunks} chunks.")

    # Figures are optional: every failure below is logged and never fails indexing.
    # They are staged (not yet visible) and analysed before the text is embedded;
    # the chunk text itself is never changed by them.
    with api_usage.stage("images_prepare"):
        staged = _prepare_images(job_id, document_id, course_id, filename, content, sections, chunks,
                                 skipped_images, stage, analyse=not defer_images)
    try:
        index_jobs.check(job_id)

        stage("embedding", 25)
        with index_jobs.document_lock(document_id):
            index_jobs.check(job_id)
            index_started = time.perf_counter()
            logger.info("document.vector_index.start document=%s chunks=%s", document_id, len(chunks))
            try:
                with api_usage.stage("text_index"):
                    count = index_document(
                        document_id,
                        filename,
                        course_id,
                        owner_id,
                        chunks,
                        retrieval_enabled=retrieval_enabled,
                        should_stop=index_jobs.stopper(job_id),
                        on_progress=lambda done, total: stage("embedding", 25 + 60 * done // max(1, total)),
                    )
            except index_jobs.IndexCancelled:
                # The cancelled reindex removed the old chunks; remove the old images too.
                _drop_images(course_id, document_id)
                raise
            except DocumentCourseConflictError as exc:
                logger.warning("document.index.conflict document=%s course=%s error=%s", document_id, course_id, exc)
                raise AppError("B0406", str(exc)) from exc
            except Exception as exc:
                logger.exception("document.vector_index.error document=%s course=%s", document_id, course_id)
                # The failed reindex removed the old chunks; remove the old images too.
                _drop_images(course_id, document_id)
                # Details (provider response bodies, store errors) are logged above, not returned;
                # the code names the cause (embedding provider, vector store, disk).
                code = errors.code_for_exception(exc, "B0499", store_default="B0503")
                raise AppError(code, "Indexing failed. Check the backend logs for details.") from exc

            logger.info(
                "document.vector_index.finish document=%s indexed_chunks=%s duration_ms=%.2f",
                document_id, count, (time.perf_counter() - index_started) * 1000,
            )
            # The document is course material now; it no longer shapes /exam papers.
            try:
                if blueprints.delete_blueprint(course_id, document_id):
                    logger.info("document.exam_blueprint.removed document=%s reason=role_changed",
                                document_id)
            except Exception as exc:
                logger.exception("document.exam_blueprint.remove_error document=%s", document_id)
                code = errors.code_for_exception(exc, "B0499", store_default="B0503")
                raise AppError(code, "Indexing failed. Check the backend logs for details.") from exc

            # Figures are optional: a failure is logged and never fails indexing.
            stage("images", 90)
            with api_usage.stage("images_commit"):
                _commit_images(staged, document_id, filename, course_id, owner_id, retrieval_enabled)
    finally:
        # Nothing staged survives a failed or cancelled run (no-op after a commit).
        document_images.discard_images(staged)

    # Suggestions run as a separate Moodle background task so slow LLM
    # generation never holds up indexing completion or the document status.
    suggestions = []
    if generate_suggestions:
        stage("suggestions", 95)
        suggestions_started = time.perf_counter()
        try:
            suggestions = generate_document_suggestions(filename, sections)
            logger.info(
                "document.suggestions.finish document=%s suggestions=%s duration_ms=%.2f",
                document_id, len(suggestions),
                (time.perf_counter() - suggestions_started) * 1000,
            )
        except Exception:
            logger.exception("document.suggestions.error document=%s", document_id)

    logger.info(
        "document.index.finish document=%s total_ms=%.2f",
        document_id, (time.perf_counter() - started) * 1000,
    )
    return IndexResponse(
        document_id=document_id,
        filename=filename,
        course_id=course_id,
        indexed_chunks=count,
        status="ready",
        suggestions=suggestions,
    )


def _blueprint_summary(blueprint: blueprints.ExamBlueprint) -> ExamBlueprintSummary:
    """The detected structure as returned to Moodle."""
    return ExamBlueprintSummary(
        description=blueprints.describe(blueprint),
        question_count=blueprint.question_count(),
        total_marks=blueprint.total_marks,
        duration_minutes=blueprint.duration_minutes,
        sections=[section.model_dump(mode="json") for section in blueprint.sections],
    )


def _index_past_exam(job_id: str, document_id: str, course_id: int, filename: str, content: bytes,
                     enabled: bool, started: float) -> IndexResponse:
    """Store a past paper's structure for /exam. The paper is never embedded.

    An unchanged file (same SHA-256) reuses its stored blueprint without an LLM
    call, so a Moodle reindex costs nothing. Any vectors and figures left from
    an earlier upload of this document as course material are removed, so the
    paper's questions can never be retrieved in chat. ``enabled`` mirrors
    ``retrieval_enabled``: a disabled paper does not shape /exam papers.
    Errors: 409 (document_id indexed in another course), 422 (unparseable or
    not an exam paper), 502 (analysis failed; details are logged, not returned).
    """
    indexed_course = document_course(document_id)
    if indexed_course is not None and indexed_course != course_id:
        raise AppError("B0406", f"Document '{document_id}' belongs to another course.")
    index_jobs.update(job_id, stage="extracting", progress=10)
    try:
        sections = extract_sections(filename, content)
    except DocumentParseError as exc:
        logger.warning("document.parse.error document=%s filename=%s error=%s", document_id, filename, exc)
        raise AppError(exc.app_code, str(exc)) from exc

    sha256 = blueprints.content_hash(content)
    blueprint = blueprints.stored_blueprint(course_id, document_id, sha256)
    reused = blueprint is not None
    if blueprint is None:
        index_jobs.update(job_id, stage="analysing", progress=30)
        analysis_started = time.perf_counter()
        try:
            blueprint = blueprints.analyse_paper(filename, sections)
        except blueprints.NotAnExamPaper as exc:
            logger.info("document.exam_blueprint.not_exam document=%s", document_id)
            raise AppError("B0310", "This document does not look like an exam paper, "
                                    "so no exam structure was saved.") from exc
        except (ProviderError, ValueError) as exc:
            logger.exception("document.exam_blueprint.error document=%s", document_id)
            raise AppError(errors.code_for_exception(exc, "A0407"),
                           "Exam structure analysis failed. Please try again later.") from exc
        logger.info("document.exam_blueprint.analysed document=%s sections=%s questions=%s "
                    "duration_ms=%.2f", document_id, len(blueprint.sections),
                    blueprint.question_count(), (time.perf_counter() - analysis_started) * 1000)

    with index_jobs.document_lock(document_id):
        index_jobs.check(job_id)
        # Claim the id first: a concurrent upload of the same id to another course loses here (409)
        # before anything of this course is removed.
        try:
            blueprints.save_blueprint(course_id, document_id, filename, sha256, blueprint, enabled)
        except blueprints.BlueprintConflict as exc:
            raise AppError("B0407", str(exc)) from exc
        # A past paper must never be searchable: drop any earlier course-material copy.
        removed = delete_document(document_id, course_id)
        document_images.delete_document_images(course_id, document_id)
    logger.info("document.index.finish document=%s role=past_exam reused=%s removed_chunks=%s "
                "total_ms=%.2f", document_id, reused, removed, (time.perf_counter() - started) * 1000)
    return IndexResponse(
        document_id=document_id, filename=filename, course_id=course_id, indexed_chunks=0,
        status="ready", suggestions=[], document_role=blueprints.PAST_EXAM_ROLE,
        exam_blueprint=_blueprint_summary(blueprint),
    )


class SuggestionResponse(BaseModel):
    """Response of ``POST /documents/suggestions``."""
    document_id: str
    suggestions: list[str]


@router.post("/suggestions", response_model=SuggestionResponse)
def regenerate_suggestions(
    file: Annotated[UploadFile, File()],
    document_id: Annotated[str, Form(min_length=1, max_length=100)],
):
    """Generate starter questions for a document without changing its vectors.

    Falls back to deterministic questions when the LLM fails, so this only
    errors on invalid uploads (400/413/415) or unparseable files (422).
    """
    started = time.perf_counter()
    filename = _upload_filename(file)
    content = _read_upload(file, filename)

    try:
        sections = extract_sections(filename, content)
    except DocumentParseError as exc:
        logger.warning("document.suggestions.parse_error document=%s filename=%s error=%s",
                       document_id, filename, exc)
        raise AppError(exc.app_code, str(exc)) from exc

    suggestions = generate_document_suggestions(filename, sections)
    logger.info(
        "document.suggestions_only.finish document=%s suggestions=%s duration_ms=%.2f",
        document_id, len(suggestions), (time.perf_counter() - started) * 1000,
    )
    return SuggestionResponse(document_id=document_id, suggestions=suggestions)


@router.post("/{document_id}/suggestions/{slot}")
def generate_one_suggestion(
    document_id: str,
    slot: int,
    file: Annotated[UploadFile, File()],
    existing_suggestions: Annotated[str, Form()] = "[]",
):
    """Generate one document-grounded suggestion without modifying indexed vectors.

    Used when a lecturer replaces a single suggestion card (``slot`` 1-3).
    ``existing_suggestions`` is a JSON array of strings the new question must
    differ from. Unlike the bulk endpoint there is no fallback: LLM or
    validation failures return 502.
    """
    if slot < 1 or slot > 3:
        raise AppError("B0904", "slot must be between 1 and 3.")

    filename = _upload_filename(file)
    content = _read_upload(file, filename)

    # Bad client input is a 422; it used to come back as a 502 with the JSON parser's text.
    try:
        existing = json.loads(existing_suggestions or "[]")
    except ValueError:
        existing = None
    if not isinstance(existing, list) or not all(isinstance(item, str) for item in existing):
        raise AppError("B0904", "existing_suggestions must be a JSON array of strings.")

    try:
        sections = extract_sections(filename, content)
        suggestion = generate_one_document_suggestion(filename, sections, existing)
    except DocumentParseError as exc:
        raise AppError(exc.app_code, str(exc)) from exc
    except Exception as exc:
        # The model's output or the provider failed; the reason stays in the log, not the response.
        logger.exception("Single suggestion generation failed for document %s slot %s", document_id, slot)
        code = errors.code_for_exception(exc, "A0007" if isinstance(exc, (ValueError, TypeError)) else "A0099")
        raise AppError(code, "Suggestion generation failed. Please try again later.") from exc

    return {"document_id": document_id, "slot": slot, "suggestion": suggestion}


@router.delete("/{document_id}", response_model=DeleteResponse)
def remove_document(document_id: str, course_id: int):
    """Delete every chunk of a document, scoped to its course (404 if none matched).

    A past exam paper has no chunks; deleting it removes its stored structure.
    Indexing runs of the document in progress are cancelled first, and the
    delete waits for a run that is already writing, so no run can re-create
    the document afterwards.
    """
    index_jobs.cancel_document(document_id, course_id)
    try:
        with index_jobs.document_lock(document_id):
            count = delete_document(document_id, course_id)
            document_images.delete_document_images(course_id, document_id)
            had_blueprint = blueprints.delete_blueprint(course_id, document_id)
    except Exception as exc:
        logger.exception("document.delete.error document=%s course=%s", document_id, course_id)
        code = errors.code_for_exception(exc, "B0902", store_default="B0504")
        raise AppError(code, "Deletion failed. Check the backend logs for details.") from exc
    if count == 0 and not had_blueprint:
        raise AppError("B0901", "Document not found in this course.")
    return DeleteResponse(document_id=document_id, deleted_chunks=count, status="deleted")


class RetrievalToggleRequest(BaseModel):
    """Body of ``PATCH /documents/{id}/retrieval``."""
    enabled: bool


@router.patch("/{document_id}/retrieval")
def toggle_retrieval(
    document_id: str,
    course_id: int,
    request: RetrievalToggleRequest,
):
    """Enable or disable a document for chat retrieval without deleting its vectors.

    For a past exam paper this includes or excludes it from /exam papers.
    """
    try:
        count = set_document_retrieval(
            document_id,
            course_id,
            request.enabled,
        )
        is_paper = blueprints.set_enabled(course_id, document_id, request.enabled)
    except Exception as exc:
        logger.exception("Retrieval toggle failed for document %s in course %s: %s", document_id, course_id, exc)
        code = errors.code_for_exception(exc, "B0903", store_default="B0503")
        raise AppError(
            code,
            f"Failed to update retrieval setting. Please try again later",
        ) from exc
    if count == 0 and not is_paper:
        raise AppError("B0901", "Document not found in this course.")

    return {
        "document_id": document_id,
        "retrieval_enabled": request.enabled,
        "updated_chunks": count,
    }
