"""Images extracted from course documents: serve, diagnose, refresh.

Protected by the API key: only the Moodle server calls it, through a plugin
endpoint that has already checked the logged-in user's access to the course.
The image is served only if it belongs to that course's document and the
document is still searchable (not deleted, disabled or replaced).

``POST /document-images/refresh`` brings a document indexed earlier up to the
current image pipeline without a re-upload: it analyses images without a
valid analysis (missing, failed, pending, or by another vision model/prompt
version) from the stored PNGs, reuses the valid ones, fills page context for
older manifests from the indexed chunks, and rebuilds the document's image
search records. It runs as a background index job (poll
``GET /documents/index-jobs/{job_id}``). New figure recovery and better
extraction need a reindex of the file, since the original file is not kept.
"""
import logging
import time

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.common import errors
from app.common.errors import AppError
from app.schemas import IndexJobResponse
from app.security import RequireApiKey
from app.providers import api_usage
from app.ingestion import document_images, image_descriptions, index_jobs
from app.retrieval import figure_relevance, vector_store

router = APIRouter(prefix="/document-images", tags=["document-images"],
                   dependencies=[RequireApiKey])
logger = logging.getLogger(__name__)

_CONTEXT_CHARS = document_images.CONTEXT_CHARS


@router.get("/diagnostics")
def image_diagnostics(
    course_id: int = Query(..., gt=0),
    document_id: str = Query(..., min_length=1, max_length=255),
):
    """Per-image report for one course document: extraction method, size, vision status and
    analysis, page context, whether it is searchable, and the images skipped with reasons.
    404 when the document has no image manifest in this course. No storage paths."""
    report = document_images.diagnostics(course_id, document_id)
    if report is None:
        raise AppError("B0703", "No image information for this document in this course.")
    return report


@router.get("/metrics")
def figure_metrics():
    """Process-wide counters of the figure relevance cascade since the backend started:
    candidates, Stage 1 rejections (by reason), Stage 2 text-judge calls and decisions,
    Stage 3 vision calls and outcomes, cache hits and misses, figures approved. Counts
    only: no questions, documents or identifiers. Compare against the per-document
    indexing ``metrics`` of the diagnostics endpoint to see whether API usage drops."""
    return {"figures": figure_relevance.metrics_snapshot()}


def _document_chunks(course_id: int, document_id: str) -> list[dict]:
    """All chunks of a course document, enabled or not, in order (for page context)."""
    result = vector_store.get_collection().get(
        where=vector_store._image_where(document_id, course_id), include=["documents", "metadatas"])
    rows = [{"text": text or "", "metadata": metadata or {}}
            for text, metadata in zip(result.get("documents") or [], result.get("metadatas") or [])]
    rows = [row for row in rows if isinstance(row["metadata"].get("chunk_index"), int)]
    return sorted(rows, key=lambda row: row["metadata"]["chunk_index"])


def _joined(texts: list[str]) -> str:
    """Consecutive chunk texts as one text, dropping the overlap a chunk repeats from the last."""
    joined = ""
    for text in texts:
        text = text.strip()
        overlap = 0
        for size in range(min(len(joined), len(text), 400), 20, -1):
            if joined.endswith(text[:size]):
                overlap = size
                break
        joined = f"{joined}\n{text[overlap:]}".strip() if joined else text
    return joined


def _fill_wide_context(entries: list[dict], chunks: list[dict]) -> int:
    """Give entries without ``context_before``/``context_after`` (indexed before progressive
    context) page-local text from the indexed chunks: the anchor chunk and the one before it,
    and the two after, only from the same page and heading. Return how many were filled."""
    by_index = {row["metadata"]["chunk_index"]: row for row in chunks}
    filled = 0
    for entry in entries:
        if "context_before" in entry:
            continue
        anchor = entry.get("anchor", -1)

        def same_place(row) -> bool:
            metadata = row["metadata"]
            return ((not entry.get("page") or metadata.get("page") == entry.get("page"))
                    and (not entry.get("heading") or (metadata.get("heading") or None) == entry.get("heading")))

        before = [by_index[i] for i in (anchor - 1, anchor) if i >= 0 and i in by_index]
        after = [by_index[i] for i in (anchor + 1, anchor + 2) if i in by_index]
        before = [row["text"] for row in before if same_place(row)]
        after = [row["text"] for row in after if same_place(row)]
        entry["context_before"] = _joined(before)[-document_images.WIDE_CONTEXT_CHARS:]
        entry["context_after"] = _joined(after)[:document_images.WIDE_CONTEXT_CHARS]
        filled += 1
    return filled


def _fill_context(entries: list[dict], chunks: list[dict]) -> int:
    """Give entries from older manifests their heading and nearby text; return how many."""
    by_index = {row["metadata"]["chunk_index"]: row for row in chunks}
    filled = 0
    for entry in entries:
        if "text_before" in entry:
            continue
        anchor = entry.get("anchor", -1)
        current = by_index.get(max(anchor, 0))
        following = by_index.get(anchor + 1) if anchor >= 0 else current
        heading = (current or following or {}).get("metadata", {}).get("heading")
        entry["heading"] = heading or None
        entry["text_before"] = (" ".join(current["text"].split())[-_CONTEXT_CHARS:]
                                if current and anchor >= 0 else "")
        entry["text_after"] = " ".join((following or {}).get("text", "").split())[:_CONTEXT_CHARS]
        entry.setdefault("method", "embedded")
        filled += 1
    return filled


def refresh_document(job_id: str, course_id: int, document_id: str) -> dict:
    """The refresh work (see the module docstring). Raises IndexCancelled when superseded."""
    data = document_images.read_manifest(course_id, document_id)
    chunks = _document_chunks(course_id, document_id)
    if data is None or not chunks:
        return {"images": 0, "indexed": 0}
    metadata = chunks[0]["metadata"]
    entries = [dict(entry) for entry in data.get("images", [])]
    filled = _fill_context(entries, chunks)
    _fill_wide_context(entries, chunks)
    index_jobs.update(job_id, stage="describing", progress=20)
    stats = image_descriptions.analyse_entries(
        document_id, entries,
        lambda image_id: document_images.stored_png(course_id, document_id, image_id),
        previous={entry["image_id"]: entry for entry in entries},
        should_stop=index_jobs.stopper(job_id),
        shared=document_images.course_analyses(course_id, document_id))
    index_jobs.update(job_id, stage="images", progress=90)
    with index_jobs.document_lock(document_id):
        index_jobs.check(job_id)
        if document_images.read_manifest(course_id, document_id) is None:
            return {"images": 0, "indexed": 0}         # deleted or replaced meanwhile
        records = image_descriptions.search_records(entries)
        indexed = vector_store.index_image_records(
            document_id, str(metadata.get("filename", "")), course_id, int(metadata.get("owner_id") or 0),
            records, retrieval_enabled=bool(metadata.get("retrieval_enabled", True)))
        result = {"images": len(entries), "indexed": indexed, "context_filled": filled, **stats}
        document_images.update_manifest(course_id, document_id, entries, refresh=result)
    return result


def _background_refresh(job_id: str, course_id: int, document_id: str) -> None:
    started = time.perf_counter()
    try:
        index_jobs.check(job_id)
        index_jobs.update(job_id, status=index_jobs.PROCESSING, stage="starting", progress=5)
        with api_usage.track("index", document_id, "image refresh") as usage:
            usage.extra["job_id"] = job_id
            result = refresh_document(job_id, course_id, document_id)
            usage.extra.update(
                images_discovered=result.get("images", 0), images_processed=result.get("sent", 0),
                images_retained=result.get("retained", 0), images_discarded=result.get("discarded", 0),
                images_skipped=0)
    except index_jobs.IndexCancelled:
        index_jobs.update(job_id, status=index_jobs.CANCELLED, stage="cancelled",
                          error="The image refresh was cancelled by a newer upload or a delete.",
                          error_code=409, code=errors.full_code("B0403", 409))
    except Exception as exc:
        logger.exception("document_images.refresh.error job=%s document=%s", job_id, document_id)
        # The code names the cause (provider, vector store, disk); the message stays generic.
        code = errors.code_for_exception(exc, "B0706", store_default="B0503")
        status = errors.status_for(code)
        index_jobs.update(job_id, status=index_jobs.FAILED, stage="failed",
                          error="Image refresh failed. Check the backend logs for details.", error_code=status,
                          code=errors.full_code(code, status))
    else:
        logger.info("document_images.refresh.finish job=%s document=%s result=%s duration_ms=%.0f",
                    job_id, document_id, result, (time.perf_counter() - started) * 1000)
        index_jobs.update(job_id, status=index_jobs.READY, stage="done", progress=100, result=result)
    finally:
        index_jobs.finish(job_id)


@router.post("/refresh", response_model=IndexJobResponse, status_code=202)
def refresh_document_images(
    course_id: int = Query(..., gt=0),
    document_id: str = Query(..., min_length=1, max_length=255),
):
    """Queue an image refresh for one course document (202 with the job).

    404 when the document has no stored images in this course; 409 while the
    document is being indexed (the refresh would only be superseded); a refresh
    already running for the document is returned instead of a second one.
    """
    if document_images.read_manifest(course_id, document_id) is None:
        raise AppError("B0703", "No stored images for this document in this course.")
    marker = "image-refresh:" + image_descriptions.vision_id(image_descriptions.vision_selection())
    active = index_jobs.active_runs(document_id)
    if any(run["sha256"] != marker for run in active):
        raise AppError("B0405", "The document is being indexed; refresh its images afterwards.")
    try:
        record, created = index_jobs.create(document_id, course_id, "images", marker, background=True)
    except index_jobs.JobQueueFull as exc:
        raise AppError("B0401", "The indexing queue is full. Try again in a few minutes.") from exc
    if created:
        index_jobs.submit(record["job_id"], lambda: _background_refresh(record["job_id"], course_id, document_id))
    logger.info("document_images.refresh.%s job=%s document=%s course=%s",
                "queued" if created else "reused", record["job_id"], document_id, course_id)
    return IndexJobResponse(**record)


@router.get("/{image_id}", response_class=FileResponse)
def read_document_image(
    image_id: str,
    course_id: int = Query(..., gt=0),
    document_id: str = Query(..., min_length=1, max_length=255),
):
    """Return the PNG. 404 when unknown, not in this course document, or not searchable."""
    path = document_images.image_path(image_id, course_id, document_id, vector_store.document_visible)
    if path is None:
        logger.info("document_image.not_found course=%s", course_id)
        raise AppError("B0703", "Image not found.")
    return FileResponse(path, media_type="image/png", filename=f"{image_id}.png",
                        headers={"Cache-Control": "private, no-store"})
