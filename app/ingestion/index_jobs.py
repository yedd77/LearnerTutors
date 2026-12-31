"""Background indexing jobs: run the indexing pipeline off the request thread.

``POST /documents/index-jobs`` validates the upload, records a job and returns
202 at once; a small worker pool (``INDEXING_WORKERS``) runs the same pipeline
as the synchronous ``POST /documents/index``. Moodle polls
``GET /documents/index-jobs/{job_id}`` for status, stage and progress.

Records are JSON files in ``storage/index_jobs/<job_id>.json`` (job ids are
random hex, never Moodle input), so status survives a restart. The uploaded
bytes are kept only in memory: a job that was queued or running when the
process stopped is marked failed at the next start, and Moodle uploads again.

Safety rules:

* One lock per document (``document_lock``) orders every write and delete of a
  document's vectors, images and blueprint, for background and synchronous
  indexing alike.
* Every run, synchronous ones included, has a cancel flag. Deleting a
  document or uploading a newer version of it cancels the runs in progress,
  and a run checks its flag before writing and between embedding batches, so
  a job can never re-create data after its document was deleted.
* Submitting identical content (same SHA-256) for a document that already has
  an active job returns that job instead of indexing twice.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.config import ROOT, get_settings

logger = logging.getLogger(__name__)

JOB_ROOT = ROOT / "storage" / "index_jobs"

QUEUED, PROCESSING, READY, FAILED, CANCELLED = "queued", "processing", "ready", "failed", "cancelled"
ACTIVE_STATUSES = frozenset({QUEUED, PROCESSING})
INTERRUPTED_MESSAGE = "Indexing was interrupted by a backend restart. Upload the document again."


class IndexCancelled(Exception):
    """The run was cancelled because its document was deleted or replaced by a newer upload."""


class JobQueueFull(Exception):
    """Too many background jobs are waiting (``INDEXING_QUEUE_LIMIT``)."""


_lock = threading.Lock()                     # guards everything below
_jobs: dict[str, dict] = {}                  # records of this process's jobs, by job id
_cancel: dict[str, threading.Event] = {}     # cancel flags of runs in progress
_document_locks: dict[str, threading.Lock] = {}
_futures: dict[str, Future] = {}
_executor: ThreadPoolExecutor | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _path(job_id: str) -> Path:
    return JOB_ROOT / f"{job_id}.json"


def _save(record: dict) -> None:
    """Write a record atomically (temp file + rename). Failures are logged, never raised:
    the in-memory record stays authoritative for this process."""
    try:
        JOB_ROOT.mkdir(parents=True, exist_ok=True)
        path = _path(record["job_id"])
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(record), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        logger.exception("index_job.save_failed job=%s", record.get("job_id"))


def _load(job_id: str) -> dict | None:
    if not job_id.isalnum() or len(job_id) != 32:
        return None                          # only ids this module generated can form a path
    try:
        return json.loads(_path(job_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def document_lock(document_id: str) -> threading.Lock:
    """The lock that orders writes and deletes of one document (ids are unique across courses)."""
    with _lock:
        return _document_locks.setdefault(str(document_id), threading.Lock())


def create(document_id: str, course_id: int, filename: str, sha256: str, *,
           background: bool) -> tuple[dict, bool]:
    """Register a run and return ``(record, created)``.

    For a background request with the same content as an active job of this
    document, returns that job and ``created=False``. Otherwise any active runs
    of the document in the same course are cancelled (the newest upload wins)
    and a new record is created; only background records are written to disk.
    Runs of another course are left alone: that upload fails its own
    course-ownership check (B0406) instead of aborting this course's run. Raises JobQueueFull
    when ``INDEXING_QUEUE_LIMIT`` background jobs are already waiting.
    """
    document_id = str(document_id)
    with _lock:
        active = [r for r in _jobs.values()
                  if r["document_id"] == document_id and r["status"] in ACTIVE_STATUSES]
        if background:
            for record in active:
                if (record["background"] and record["sha256"] == sha256
                        and record["course_id"] == int(course_id) and not _cancel[record["job_id"]].is_set()):
                    return dict(record), False
            queued = sum(1 for r in _jobs.values() if r["background"] and r["status"] == QUEUED)
            if queued >= max(1, get_settings().indexing_queue_limit):
                raise JobQueueFull()
        for record in active:
            if record["course_id"] != int(course_id):
                continue
            _cancel[record["job_id"]].set()
            logger.info("index_job.superseded job=%s document=%s", record["job_id"], document_id)
        now = _now()
        record = {
            "job_id": uuid.uuid4().hex, "document_id": document_id, "course_id": int(course_id),
            "filename": filename, "sha256": sha256, "background": background,
            "status": QUEUED, "stage": "queued", "progress": 0,
            "error": None, "error_code": None, "code": None, "result": None,
            "created_at": now, "updated_at": now,
        }
        _jobs[record["job_id"]] = record
        _cancel[record["job_id"]] = threading.Event()
        snapshot = dict(record)
    if background:
        _save(snapshot)
    return snapshot, True


def update(job_id: str, **fields: Any) -> None:
    """Merge ``fields`` into a record (progress never moves backwards) and persist it."""
    with _lock:
        record = _jobs.get(job_id)
        if record is None:
            return
        if "progress" in fields:
            fields["progress"] = max(int(record["progress"]), min(100, int(fields["progress"])))
        record.update(fields, updated_at=_now())
        snapshot = dict(record)
    if snapshot["background"]:
        _save(snapshot)
        with _lock:
            gone = job_id not in _jobs
        if gone:
            # Deleted while it was being written (delete_course_records): don't leave it behind.
            _path(job_id).unlink(missing_ok=True)


def finish(job_id: str) -> None:
    """Forget a finished run's cancel flag and future; its record stays readable.
    A synchronous run's record is dropped entirely (it was never persisted)."""
    with _lock:
        _cancel.pop(job_id, None)
        _futures.pop(job_id, None)
        record = _jobs.get(job_id)
        if record is not None and not record["background"]:
            _jobs.pop(job_id, None)


def get(job_id: str, course_id: int) -> dict | None:
    """The job's record, or None when unknown or belonging to another course."""
    with _lock:
        record = dict(_jobs[job_id]) if job_id in _jobs else None
    if record is None:
        record = _load(job_id)
    if record is None or not record.get("background") or record.get("course_id") != int(course_id):
        return None
    return record


def stopper(job_id: str) -> Callable[[], bool]:
    """A callable that is True once the run was cancelled."""
    with _lock:
        event = _cancel.get(job_id) or threading.Event()
    return event.is_set


def check(job_id: str) -> None:
    """Raise IndexCancelled if the run was cancelled."""
    if stopper(job_id)():
        raise IndexCancelled()


def active_runs(document_id: str) -> list[dict]:
    """Copies of the document's queued or processing runs (any course)."""
    with _lock:
        return [dict(r) for r in _jobs.values()
                if r["document_id"] == str(document_id) and r["status"] in ACTIVE_STATUSES
                and r["job_id"] in _cancel and not _cancel[r["job_id"]].is_set()]


def cancel_document(document_id: str, course_id: int) -> int:
    """Cancel every active run of a document in this course; return how many."""
    cancelled = 0
    with _lock:
        for record in _jobs.values():
            if (record["document_id"] == str(document_id) and record["course_id"] == int(course_id)
                    and record["status"] in ACTIVE_STATUSES and record["job_id"] in _cancel):
                _cancel[record["job_id"]].set()
                cancelled += 1
    if cancelled:
        logger.info("index_job.cancelled document=%s course=%s runs=%s", document_id, course_id, cancelled)
    return cancelled


def cancel_course(course_id: int) -> int:
    """Cancel every queued or running run of a course (any document); return how many."""
    cancelled = 0
    with _lock:
        for record in _jobs.values():
            if (record["course_id"] == int(course_id) and record["status"] in ACTIVE_STATUSES
                    and record["job_id"] in _cancel and not _cancel[record["job_id"]].is_set()):
                _cancel[record["job_id"]].set()
                cancelled += 1
    if cancelled:
        logger.info("index_job.course_cancelled course=%s runs=%s", course_id, cancelled)
    return cancelled


def course_document_ids(course_id: int) -> set[str]:
    """Document ids of this course's job records (in memory and on disk)."""
    with _lock:
        ids = {str(r["document_id"]) for r in _jobs.values() if r["course_id"] == int(course_id)}
    if JOB_ROOT.exists():
        for path in JOB_ROOT.glob("*.json"):
            record = _load(path.stem)
            if record is not None and record.get("course_id") == int(course_id):
                ids.add(str(record.get("document_id")))
    return ids


def delete_course_records(course_id: int) -> int:
    """Remove every job record of a course, finished or not; return how many.

    The in-memory entries go too, so a cancelled run still winding down cannot
    write its record back (``update`` ignores unknown jobs). Its cancel flag stays
    set until the run finishes.
    """
    removed: set[str] = set()
    with _lock:
        for job_id in [job_id for job_id, r in _jobs.items() if r["course_id"] == int(course_id)]:
            _jobs.pop(job_id, None)
            removed.add(job_id)
    if JOB_ROOT.exists():
        for path in JOB_ROOT.glob("*.json"):
            record = _load(path.stem)
            if record is not None and record.get("course_id") == int(course_id):
                path.unlink(missing_ok=True)
                removed.add(path.stem)
    return len(removed)


def submit(job_id: str, work: Callable[[], None]) -> None:
    """Run ``work`` on the indexing pool (``INDEXING_WORKERS`` threads, created on first use)."""
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=max(1, get_settings().indexing_workers),
                                           thread_name_prefix="indexing")
        _futures[job_id] = _executor.submit(work)


def recover_interrupted() -> int:
    """Mark jobs left queued/processing by a previous process as failed; return how many."""
    if not JOB_ROOT.exists():
        return 0
    recovered = 0
    for path in JOB_ROOT.glob("*.json"):
        record = _load(path.stem)
        if record is None or record.get("status") not in ACTIVE_STATUSES:
            continue
        with _lock:
            if record["job_id"] in _jobs:
                continue                     # a job of this process, still running
        record.update(status=FAILED, stage="interrupted", error=INTERRUPTED_MESSAGE,
                      error_code=503, code="B0404-503", updated_at=_now())
        _save(record)
        recovered += 1
    if recovered:
        logger.warning("index_job.recovered_interrupted count=%s", recovered)
    return recovered


def cleanup_expired() -> int:
    """Delete finished job records older than ``INDEX_JOB_TTL_HOURS``; return how many."""
    if not JOB_ROOT.exists():
        return 0
    cutoff = time.time() - max(1, get_settings().index_job_ttl_hours) * 3600
    removed = 0
    for path in JOB_ROOT.glob("*.json"):
        try:
            if path.stat().st_mtime >= cutoff:
                continue
        except OSError:
            continue
        record = _load(path.stem)
        if record is not None and record.get("status") in ACTIVE_STATUSES:
            continue
        path.unlink(missing_ok=True)
        with _lock:
            _jobs.pop(path.stem, None)
        removed += 1
    return removed


def shutdown() -> bool:
    """Stop the pool without waiting; queued jobs are marked failed at the next start."""
    global _executor
    with _lock:
        executor, _executor = _executor, None
    if executor is None:
        return False
    executor.shutdown(wait=False, cancel_futures=True)
    return True


def reset_for_tests() -> None:
    """Drop all in-memory state (tests only)."""
    shutdown()
    with _lock:
        _jobs.clear()
        _cancel.clear()
        _futures.clear()
        _document_locks.clear()
