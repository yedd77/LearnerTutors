# Track Spec: Test Harness & Core Coverage

## Goal
A fast, offline pytest suite that verifies the backend's security-critical and core logic. It runs with `pytest` from the repo root, with no network access and no real provider keys.

## Requirements
- Add `pytest` and `pytest-asyncio` (if needed) to a dev requirements file, plus `tests/` with `conftest.py`.
- Fixtures:
  - A temporary `CHROMA_PATH` and `storage/` (monkeypatch `RUNTIME_CONFIG_PATH`), a test `RAG_API_KEY`, and a generated `RUNTIME_CONFIG_ENCRYPTION_KEY`.
  - Reset the `get_settings` cache and `vector_store.reset_vector_store_cache()` between tests.
  - Stub `embedding_provider.embed_texts` with deterministic fake vectors, and stub the `llm_provider` generation functions.
  - A FastAPI `TestClient` built from `app.main.app`.
- Tests cover:
  1. **Auth.** A missing or wrong `X-RAG-API-Key` returns 401/403 on `/api/v1/chat`, `/documents` and `/admin`.
  2. **Retrieval isolation (`search_course`).** Other courses are never returned; other users' `personal` docs are never returned; `course` docs only when `include_course_documents=True`; disabled docs are excluded.
  3. **Router.** Each slash command maps to its tool, an explicit `tool_id` takes precedence, natural-language aliases route correctly, and the default is `ask`.
  4. **Prompt builder.** `_fill` replaces known placeholders and leaves braces in content intact; `build_prompt_bundle` has the core system prompt and the tool's user prompt.
  5. **Chunker and parser.** Overlap and page preservation; TXT/MD parsing; an empty file raises `DocumentParseError`.
  6. **Admin config.** A round-trip encrypts keys on disk (no plaintext in `runtime_config.json`); GET returns only booleans; mismatched `reuse_chat_api_key` returns 422; the clear flags remove keys.
  7. **Documents API.** Unsupported extension → 415; oversized → 413; a course conflict → 409; index → chat returns sources with `[S1]` markers.
  8. **Illustration signatures.** A valid signature is served; an expired or tampered one is rejected.

## Acceptance Criteria
- `pytest -q` passes locally on Windows and POSIX in under 30 seconds with no network access.
- Running a single test works: `pytest tests/test_router.py::test_exam_command -q`.
- The tests do not touch the real `storage/` directory.

## Out of Scope
- CI configuration, coverage gates, and live-provider integration tests.
- Refactoring application code. Only minimal seams are allowed, and only if they are strictly needed for testability; record them in decision-log.md.

## Technical Notes
- `app/config.py` reads `.env` at import time (`load_dotenv()`), so set test env vars in `conftest.py` before importing `app`.
- `api/chat.py` creates its `ThreadPoolExecutor` at import time, which is fine for tests.
- `get_settings` caches on the runtime-config mtime. Monkeypatch `app.config._settings_cache = None` to reset it.
- Chroma: use `tmp_path` per session to keep it fast.

## Dependencies
None.
