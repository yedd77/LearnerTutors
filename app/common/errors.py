"""Error codes returned with every API error (see docs/error-codes.pdf).

A code is ``<origin><SS><CC>``: one origin letter (A = AI provider, B = backend,
C = Moodle, defined in the plugin), a two-digit subsystem and a two-digit
cause. The full code adds the HTTP status, e.g. ``B0303-413``. Codes are
permanent: never renumber or reuse one.

API error bodies keep ``detail`` unchanged and add ``code``, ``display``
(``"Backend returned error code B0303-413"``) and ``request_id``.

``AppError`` is an ``HTTPException``, so existing ``except HTTPException``
handling keeps working. ``code_for_exception`` picks a code for an
unexpected exception at a catch-all (provider, ChromaDB, disk), without
exposing its text.
"""
from __future__ import annotations

import errno
import os
import re
import sqlite3
import traceback
from dataclasses import dataclass

from fastapi import HTTPException

ORIGINS = {"A": "AI provider", "B": "Backend", "C": "Moodle"}
CODE_FORMAT = re.compile(r"^[ABC]\d{4}$")


@dataclass(frozen=True)
class ErrorCode:
    """One registered code: its HTTP status (None = the status it was raised with) and meaning."""
    code: str
    status: int | None
    meaning: str


# A: every subsystem shares the same cause numbers (A0003 chat rate limit, A0103 embedding rate limit).
PROVIDER_SUBSYSTEMS = {
    "00": "Chat LLM",
    "01": "Embeddings",
    "02": "Vision (figure descriptions)",
    "03": "Image generation (illustrations)",
    "04": "Structured output",
}
PROVIDER_CAUSES = {
    "01": "API key rejected",
    "02": "Model not found or not allowed",
    "03": "Rate limit or quota reached",
    "04": "Provider server error",
    "05": "Timeout or connection failure",
    "06": "Empty response",
    "07": "Malformed or invalid output",
    "08": "Provider not supported",
    "09": "No model configured",
    "10": "API key not configured",
    "99": "Unexpected provider error",
}

_BACKEND = [
    # B00 authentication and signed links
    ("B0001", 503, "RAG_API_KEY not set or too short"),
    ("B0002", 401, "Invalid or missing API key"),
    ("B0003", 403, "Illustration signature invalid"),
    ("B0004", 403, "Illustration link expired"),
    ("B0005", 422, "Pending approval invalid or expired"),
    # B01 configuration
    ("B0101", 503, "Encryption key missing or invalid"),
    ("B0102", 503, "Stored provider credential cannot be decrypted"),
    ("B0103", 500, "Runtime config file invalid"),
    ("B0104", 500, "Runtime config could not be saved"),
    ("B0105", 422, "Admin input invalid"),
    ("B0106", 500, "Prompt template missing"),
    # B02 chat requests
    ("B0201", 422, "Malformed request body"),
    ("B0202", 422, "Unknown or removed tool"),
    ("B0203", 422, "Slash command sent with no request"),
    ("B0299", 500, "Unexpected chat failure"),
    # B03 upload and parsing
    ("B0301", 415, "Unsupported file type"),
    ("B0302", 400, "Invalid Content-Length header"),
    ("B0303", 413, "File too large"),
    ("B0304", 400, "Uploaded file is empty"),
    ("B0305", 400, "Personal upload or invalid document_role"),
    ("B0306", 422, "File could not be parsed"),
    ("B0307", 422, "PDF over the page limit"),
    ("B0308", 422, "No extractable text, or scanned PDF"),
    ("B0309", 413, "File produces too many chunks"),
    ("B0310", 422, "Not an exam paper"),
    # B04 indexing jobs and queue
    ("B0401", 429, "Indexing queue full"),
    ("B0402", 404, "Indexing job not found"),
    ("B0403", 409, "Indexing cancelled"),
    ("B0404", 503, "Job interrupted by a server restart"),
    ("B0405", 409, "Document still indexing"),
    ("B0406", 409, "Document belongs to another course"),
    ("B0407", 409, "Exam blueprint conflict"),
    ("B0499", 502, "Indexing failed, cause unknown"),
    # B05 ChromaDB vector store
    ("B0501", 503, "Vector store cannot be opened"),
    ("B0502", 500, "Vector search failed"),
    ("B0503", 500, "Vector write failed"),
    ("B0504", 500, "Vector delete failed"),
    ("B0505", 409, "Embedding dimension mismatch: reindex required"),
    ("B0506", 500, "Vector query filter rejected"),
    ("B0507", 500, "Duplicate chunk id"),
    ("B0508", 500, "Internal or corrupted vector store"),
    # B06 retrieval
    ("B0601", 500, "Keyword index build failed"),
    ("B0602", 503, "Retrieval worker pool unavailable"),
    # B07 file storage
    ("B0701", 500, "Storage folder not writable"),
    ("B0702", 507, "Disk full"),
    ("B0703", 404, "File not found"),
    ("B0704", 410, "File expired and deleted"),
    ("B0705", 500, "Index job record could not be saved"),
    ("B0706", 500, "Image, blueprint or illustration could not be saved"),
    # B08 workflow and generation pipeline
    ("B0801", 500, "Workflow step limit reached"),
    ("B0802", 500, "Study sheet PDF could not be rendered"),
    ("B0803", 500, "Exam PDF could not be rendered"),
    ("B0804", None, "Figure processing failed"),
    # B09 document management
    ("B0901", 404, "Document not found in this course"),
    ("B0902", 500, "Deletion failed"),
    ("B0903", 500, "Retrieval toggle failed"),
    ("B0904", 422, "Suggestion request invalid"),
    ("B0905", 500, "Course data deletion failed"),
    # B99 safety net: an error raised without a code
    ("B9999", None, "Error raised without a code"),
]

CODES: dict[str, ErrorCode] = {
    f"A{sub}{cause}": ErrorCode(f"A{sub}{cause}", 502, f"{area}: {meaning}")
    for sub, area in PROVIDER_SUBSYSTEMS.items()
    for cause, meaning in PROVIDER_CAUSES.items()
}
CODES.update({code: ErrorCode(code, status, meaning) for code, status, meaning in _BACKEND})

UNCLASSIFIED = "B9999"


def full_code(code: str, status: int | None) -> str:
    """``B0303`` + 413 -> ``B0303-413``; the bare code when there is no status."""
    return f"{code}-{status}" if status else code


def display(full: str) -> str:
    """The text Moodle shows: ``Backend returned error code B0303-413``."""
    return f"{ORIGINS.get(full[:1], 'Backend')} returned error code {full}"


def provider_code(subsystem: str, cause: str) -> str:
    """``A`` + subsystem + cause, falling back to the subsystem's 99 for an unknown cause."""
    code = f"A{subsystem}{cause}"
    return code if code in CODES else f"A{subsystem}99"


def cause_for_status(status: int | None) -> str:
    """Provider cause for an upstream HTTP status (401/403 key, 404 model, 429 limit, 5xx server)."""
    if status in (401, 403):
        return "01"
    if status == 404:
        return "02"
    if status == 429:
        return "03"
    if status == 408:
        return "05"
    if status is not None and status >= 500:
        return "04"
    return "99"


class AppError(HTTPException):
    """An HTTPException that carries a registered error code.

    ``detail`` defaults to the code's meaning; pass the existing client-safe
    message to keep responses unchanged. ``status`` overrides the registry
    status (only B9999 needs it).
    """

    def __init__(self, code: str, detail: str | None = None, *, status: int | None = None,
                 headers: dict[str, str] | None = None):
        entry = CODES[code]                     # KeyError: an unregistered code is a bug
        super().__init__(status or entry.status or 500, detail or entry.meaning, headers)
        self.code = code

    @property
    def full_code(self) -> str:
        return full_code(self.code, self.status_code)


def status_for(code: str, default: int = 500) -> int:
    """HTTP status registered for ``code`` (``default`` when it has none)."""
    entry = CODES.get(code)
    return (entry.status if entry and entry.status else default)


# --------------------------------------------------------------------------- classification
_DIMENSION_MISMATCH = "expecting embedding with dimension"


def _raised_in_chromadb(exc: BaseException) -> bool:
    """True if any frame of the exception's traceback is inside the chromadb package."""
    marker = f"{os.sep}chromadb{os.sep}"
    return any(marker in frame.filename for frame in traceback.extract_tb(exc.__traceback__))


def _chroma_code(exc: BaseException, store_default: str) -> str | None:
    """B05xx for a ChromaDB failure (class names from chromadb 1.5.9), else None."""
    try:
        from chromadb import errors as chroma_errors
    except ImportError:                          # pragma: no cover - chromadb is a dependency
        return None
    if isinstance(exc, chroma_errors.ChromaError):
        if (isinstance(exc, chroma_errors.InvalidDimensionException)
                or _DIMENSION_MISMATCH in str(exc).lower()):
            return "B0505"
        if isinstance(exc, (chroma_errors.VersionMismatchError, chroma_errors.NotFoundError)):
            return "B0501"
        if isinstance(exc, (chroma_errors.DuplicateIDError, chroma_errors.IDAlreadyExistsError,
                            chroma_errors.UniqueConstraintError)):
            return "B0507"
        if isinstance(exc, chroma_errors.BatchSizeExceededError):
            return "B0503"
        if isinstance(exc, chroma_errors.InvalidArgumentError):
            return "B0506"
        if isinstance(exc, chroma_errors.InternalError):
            return "B0508"
        return store_default
    if not _raised_in_chromadb(exc):
        return None
    if isinstance(exc, sqlite3.Error):
        return "B0508"
    if isinstance(exc, (ValueError, TypeError)):
        return "B0506"                           # chromadb's own argument checks, e.g. a bad where filter
    return store_default


def code_for_exception(exc: BaseException, default: str, *, store_default: str = "B0502") -> str:
    """The error code for an unexpected exception caught at a catch-all.

    Order: an ``AppError``'s own code; ``app_code`` set by ProviderError,
    EmbeddingError and config errors; ChromaDB (``store_default`` for an
    unspecific store failure, e.g. B0503 while writing); disk errors by errno;
    the LangGraph step limit; otherwise ``default``. Never reads the message
    except to recognise ChromaDB's dimension mismatch.
    """
    if isinstance(exc, AppError):
        return exc.code
    app_code = getattr(exc, "app_code", None)
    if isinstance(app_code, str) and app_code in CODES:
        return app_code
    chroma = _chroma_code(exc, store_default)
    if chroma:
        return chroma
    if isinstance(exc, OSError) and exc.errno is not None:
        if exc.errno == errno.ENOSPC:
            return "B0702"
        if exc.errno in (errno.EACCES, errno.EPERM):
            return "B0701"
    if type(exc).__name__ == "GraphRecursionError":
        return "B0801"
    return default
