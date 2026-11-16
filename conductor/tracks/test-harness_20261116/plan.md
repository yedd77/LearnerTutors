# Plan: Test Harness & Core Coverage

Spec: `spec.md`. All tests are offline, with no real keys, no network and no writes to the real `storage/`. No application code is changed. If a test finds an app bug, it is recorded as `xfail(strict=True)` and logged in `knowledge/errors.json`, not fixed here.

## DAG

```
T1 deps+config ──► T2 conftest ──┬─► T3 auth/health
                                 ├─► T4 router + prompt builder
                                 ├─► T5 chunker + parser
                                 ├─► T6 vector-store isolation ──► T8 documents + chat API
                                 ├─► T7 admin config
                                 └─► T9 illustration signatures
                                                                  T10 verify (all tests, timing, single test, storage untouched)
```

T3–T7 and T9 are independent after T2. T8 needs T6's fixtures.

## Tasks

- [x] **T1** `requirements-dev.txt` (`-r requirements.txt` + pytest) and `pytest.ini` (`testpaths = tests`).
- [x] **T2** `tests/conftest.py`:
  - Env overrides are set **before** `app` is imported, so the real `.env` values (and the real key) are never used.
  - Per-test fixtures reset the `get_settings` cache and point `RUNTIME_CONFIG_PATH` (in both `app.config` and `app.api.admin`) at `tmp_path`.
  - A session Chroma temp dir that is cleared between tests.
  - Deterministic fake embeddings (hashed bag of words).
  - Stubs for the generator and illustration functions.
  - `client`, `auth` and `configure(**env)` fixtures.
- [x] **T3** `test_auth.py`: 401/503 on every router, `/health` and `/ready`.
- [x] **T4** `test_router.py`, `test_prompt_builder.py`.
- [x] **T5** `test_chunker.py`, `test_document_parser.py`.
- [x] **T6** `test_vector_store.py`: course, user and visibility isolation, the disabled-document filter, delete and toggle scoping, the conflict error, and re-index replacement.
- [x] **T7** `test_admin_config.py`.
- [x] **T8** `test_documents_api.py`, `test_chat_api.py`.
- [x] **T9** `test_illustrations.py`.
- [x] **T10** Verify:
  - `pytest -q` runs in under 30 s.
  - A single test can be selected.
  - The real `storage/` is untouched (before/after snapshot).
  - Record any app bugs found.

## Acceptance (from spec.md)
- [x] `pytest -q` passes in under 30 s offline. **245 passed, 5 xfailed in ~6 s**; a network guard fails any non-loopback connection (`tests/test_offline_guard.py`).
- [x] `pytest tests/test_router.py::test_exam_command -q` works (also parametrized IDs).
- [x] The real `storage/` is untouched: before/after run, mtimes (to the ns) and hashes are identical, and `tests/test_isolation.py` fails if any path resolves into `storage/`.

## Result (2026-11-16)
- 245 passed, 5 xfailed (strict) in ~6 s. A second run is identical (no state leaks between runs).
- No application code changed (`git status` shows nothing under `app/`, `eval/`, `requirements.txt`).
- **Two real bugs found and pinned, not fixed (out of scope)**: see `knowledge/errors.json`.
  - **ERR-002 (high):** `include_course_documents=false` makes `/chat` return HTTP 422. 4 strict xfails.
  - **ERR-001 (low):** `_fill` rewrites placeholders inside retrieved document text. 1 strict xfail.
- Not run: the independent evaluate-execution step (the loop-execution-evaluator agent). Self-verified against the acceptance criteria above only.
