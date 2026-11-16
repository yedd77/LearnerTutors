# Track Spec: FastAPI Lifespan Migration

## Goal
Replace the deprecated `@app.on_event("startup")` with a lifespan context manager, and clean up resources on shutdown.

## Requirements
- Add a `lifespan` async context manager in `app/main.py` and pass it to `FastAPI(..., lifespan=lifespan)`.
- Startup: the same Chroma warm-up and migration as `warm_vector_store`, with the same non-fatal failure behaviour and log events (`startup.vector_store.*`).
- Shutdown: stop the retrieval thread pool in `app/services/retrieval.py` (moved there by langgraph-rag-workflow) with `shutdown(wait=False, cancel_futures=True)`, logged as `shutdown.*`. The pool is created lazily, so a later startup in the same process gets a fresh one.

## Acceptance Criteria
- No FastAPI deprecation warnings at startup.
- A `TestClient` used as a context manager runs startup and shutdown, and the tests pass.
- If the Chroma warm-up fails, `/health` still works and `/ready` returns 503.

## Out of Scope
- Other changes to middleware or logging.

## Technical Notes
- Use `TestClient(app)` as a context manager (`with`) so the lifespan runs.

## Dependencies
- test-harness_20261116
