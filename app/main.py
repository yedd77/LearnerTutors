"""FastAPI application: routers, lifespan, request logging, /health and /ready."""
import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.common import errors
from app.config import apply_tracing_policy, get_settings

# Disable LangSmith tracing before any LangChain module is imported or used.
apply_tracing_policy()

from app.api import admin, chat, courses, document_images, documents, downloads, illustrations  # noqa: E402

# Configure application logging before importing/serving requests.
s = get_settings()
configured_log_level = getattr(logging, s.log_level.upper(), logging.INFO)
logging.basicConfig(
    level=configured_log_level,
    format="%(asctime)s %(levelname)s %(name)s [%(threadName)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
request_logger = logging.getLogger("app.requests")
request_logger.setLevel(configured_log_level)


async def warm_vector_store():
    """Initialize Chroma and run its one-time metadata migration before traffic.

    A missing or broken dependency (ImportError) stops startup; any other
    failure is logged and the service keeps running in a not-ready state.
    """
    started = time.perf_counter()
    request_logger.info("startup.vector_store.start")
    try:
        from app.retrieval.vector_store import get_collection

        collection = await asyncio.to_thread(get_collection)
        count = await asyncio.to_thread(collection.count)
        request_logger.info(
            "startup.vector_store.ready chunks=%s duration_ms=%.2f",
            count,
            (time.perf_counter() - started) * 1000,
        )
    except ImportError as exc:
        # A broken install will not fix itself: fail fast with a clear message.
        request_logger.error("startup.vector_store.import_error: %s", exc)
        raise
    except Exception:
        request_logger.exception(
            "startup.vector_store.failed duration_ms=%.2f",
            (time.perf_counter() - started) * 1000,
        )
        # Keep health/admin endpoints available for diagnosis. /ready reports
        # not_ready and the first retrieval attempt will surface the same error.


async def sweep_generated_files():
    """Delete expired temporary files (study sheet PDFs), /explain illustrations and
    finished indexing job records now and then every few minutes."""
    from app.ingestion import index_jobs
    from app.common.temp_files import cleanup_expired
    from app.tools import illustrations as illustration_store

    while True:
        try:
            await asyncio.to_thread(cleanup_expired)
        except Exception:
            request_logger.exception("generated_files.cleanup_failed")
        try:
            await asyncio.to_thread(illustration_store.cleanup_expired)
        except Exception:
            request_logger.exception("illustrations.cleanup_failed")
        try:
            await asyncio.to_thread(index_jobs.cleanup_expired)
        except Exception:
            request_logger.exception("index_jobs.cleanup_failed")
        await asyncio.sleep(max(30, get_settings().generated_files_cleanup_seconds))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up Chroma before serving traffic, sweep expired generated files in the
    background, and stop the sweeper and the retrieval thread pool on shutdown.
    Indexing jobs a previous process left unfinished are marked failed."""
    from app.ingestion import index_jobs

    await warm_vector_store()
    try:
        await asyncio.to_thread(index_jobs.recover_interrupted)
    except Exception:
        request_logger.exception("startup.index_jobs.recover_failed")
    sweeper = asyncio.create_task(sweep_generated_files())
    yield
    sweeper.cancel()
    try:
        await sweeper
    except asyncio.CancelledError:
        pass
    from app.retrieval.retrieval import shutdown_retrieval_executor

    stopped = shutdown_retrieval_executor()
    request_logger.info("shutdown.retrieval_executor stopped=%s", stopped)
    request_logger.info("shutdown.indexing_executor stopped=%s", index_jobs.shutdown())


app = FastAPI(
    title=s.app_name,
    version="0.2.0",
    description="Local Moodle RAG backend using FastAPI, ChromaDB, and AI providers.",
    docs_url=None if s.app_env == "production" else "/docs",
    redoc_url=None if s.app_env == "production" else "/redoc",
    openapi_url=None if s.app_env == "production" else "/openapi.json",
    lifespan=lifespan,
)


def _error_body(request: Request, detail, full: str) -> dict:
    """``detail`` unchanged, plus the error code, Moodle's display text and the request id."""
    return {
        "detail": detail,
        "code": full,
        "display": errors.display(full),
        "request_id": getattr(request.state, "request_id", None),
    }


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    """Every HTTPException; one raised without a code gets B9999 (a raise site to fix)."""
    if exc.status_code in (204, 304):
        return Response(status_code=exc.status_code, headers=exc.headers)
    code = exc.code if isinstance(exc, errors.AppError) else errors.UNCLASSIFIED
    full = errors.full_code(code, exc.status_code)
    return JSONResponse(_error_body(request, exc.detail, full), status_code=exc.status_code,
                        headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """FastAPI's usual 422 body (``detail`` is the list of field errors), plus B0201."""
    full = errors.full_code("B0201", 422)
    return JSONResponse(_error_body(request, jsonable_encoder(exc.errors()), full), status_code=422)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    """Anything uncaught: a safe 500 with a code; the traceback is logged by the server."""
    code = errors.code_for_exception(exc, errors.UNCLASSIFIED)
    status = errors.status_for(code)
    return JSONResponse(_error_body(request, "Internal Server Error", errors.full_code(code, status)),
                        status_code=status)


app.include_router(admin.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(courses.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")
app.include_router(illustrations.router, prefix="/api/v1")
app.include_router(downloads.router, prefix="/api/v1")
app.include_router(document_images.router, prefix="/api/v1")


@app.middleware("http")
async def log_requests(request, call_next):
    """Attach a correlation ID and log every request without logging secrets."""
    started = time.perf_counter()
    request_id = uuid.uuid4().hex
    status_code = "error"
    request.state.request_id = request_id
    client_host = request.client.host if request.client else "unknown"

    request_logger.info(
        "request.start id=%s method=%s path=%s client=%s",
        request_id,
        request.method,
        request.url.path,
        client_host,
    )

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        request_logger.exception(
            "request.error id=%s method=%s path=%s",
            request_id,
            request.method,
            request.url.path,
        )
        raise
    finally:
        request_logger.info(
            "request.finish id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            status_code,
            (time.perf_counter() - started) * 1000,
        )


@app.get("/health")
def health():
    """Liveness check: the process is up. No authentication, no dependencies."""
    return {"status": "ok", "service": s.app_name, "environment": s.app_env}


@app.get("/ready")
def ready(request: Request):
    """Readiness check: Chroma opens and reports its chunk count, otherwise 503 with B0501."""
    try:
        from app.retrieval.vector_store import get_collection

        collection = get_collection()
        return {"status": "ready", "indexed_chunks": collection.count()}
    except Exception:
        logging.exception("Readiness check failed")
        # Built directly (not raised), so it adds the error-code fields itself.
        body = _error_body(request, "backend not ready", errors.full_code("B0501", 503))
        return JSONResponse(status_code=503, content={"status": "not_ready", **body})
