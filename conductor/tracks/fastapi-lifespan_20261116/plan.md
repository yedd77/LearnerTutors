# Plan: FastAPI Lifespan Migration

- [x] **T1** `app/main.py`: a `lifespan` context manager replaces `@app.on_event("startup")`. The warm-up, its non-fatal failure and the `startup.vector_store.*` events are unchanged.
- [x] **T2** `app/services/retrieval.py`: the retrieval pool is created lazily by `get_retrieval_executor()`, and `shutdown_retrieval_executor()` stops it (`wait=False, cancel_futures=True`). A restart in the same process gets a fresh pool.
- [x] **T3** `tests/test_lifespan.py`: no deprecated hooks, startup and shutdown via `with TestClient(app)`, a restart in the same process, and a warm-up failure that leaves `/health` at 200 and `/ready` at 503.
