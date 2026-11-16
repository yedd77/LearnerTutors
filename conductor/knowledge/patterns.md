# Code Patterns & Conventions

## Architecture Patterns
- **Layered FastAPI service.** `app/api/*` routers (thin HTTP, validation, error mapping) call `app/services/*` (providers, parsing, vector store). Prompt logic lives in `prompt_registry` / `prompt_router` / `prompt_builder` plus the `app/prompts/**.md` templates.
- **Single config source.** `app.config.get_settings()` merges `.env` with `storage/runtime_config.json`. It is cached under a lock and invalidated by the file's mtime, so updates reach every worker without a restart.
- **Moodle-pushed runtime config.** `POST /api/v1/admin/config` writes atomically (temp file + `replace`), and keys are Fernet-encrypted at rest. Chat and image keys live in separate maps. Omitting a key keeps the stored one; `clear_*` flags delete it.
- **Embedding-space isolation.** The Chroma collection name is `{base}_{provider}_{model_slug}_{sha256(identity)[:8]}`, so different embedding models never share a collection.
- **Access control in the query.** `search_course` filters on `course_id` AND `retrieval_enabled` AND `visibility == "course"`. It returns `[]` without querying when `include_course_documents` is false. Personal uploads were removed (DECISION-003); legacy personal chunks are excluded by the visibility clause.
- **Prompt composition.** System message = `core/instructions.md` + `core/grounding.md` + `core/answer_format.md`. User message = the tool template filled with `{context}`/`{history}`/`{question}`.

## Common Solutions
- **Sync I/O off the event loop.** A dedicated `ThreadPoolExecutor` (`RETRIEVAL_WORKERS`) for Chroma and embeddings in chat; `asyncio.to_thread` at startup.
- **Cancellable generation.** `generate_answer_async` uses httpx / genai aio and re-raises `asyncio.CancelledError`.
- **Mtime-keyed `lru_cache`** for prompt files, so template edits are picked up without a restart.
- **Source de-duplication.** Passages are labelled `[S{i}]` and grouped into `SourceItem` by `(document_id, page)` with merged markers.
- **Batched embeddings** (OpenAI and Gemini 100 per batch, Ollama 32), with count checks.
- **Idempotent metadata migration** at startup (`retrieval_enabled` backfill).
- **Signed, expiring illustration URLs** (HMAC-SHA256 with `RAG_API_KEY`).
- **Structured logs.** `area.phase key=value duration_ms=` with a per-request `request_id` (also returned in the `X-Request-ID` header).

## Naming Conventions
- snake_case modules and functions; private helpers prefixed `_`.
- Pydantic models are named `*Request` / `*Response` / `*Item`.
- Domain errors are named `*Error(RuntimeError|ValueError)`: `ProviderError`, `EmbeddingError`, `DocumentParseError`, `DocumentCourseConflictError`.
- Tool IDs are snake_case (`exam_generation`) with short slash commands (`/exam`).
- Track IDs are `{slug}_{YYYYMMDD}`.

## Anti-patterns to Avoid
- **Duplicated provider branches.** `llm_provider.py` repeats the OpenAI/Ollama/Gemini request code three times. Don't add a fourth copy (see provider-consolidation).
- **Provider abstraction.** All chat generation goes through `services/llm_provider.py` (LangChain only; provider and model come from Moodle per request, never from `.env`) (`generate_answer_async`, `generate_messages`, `generate_structured`, `generate_structured_sync`). The old `openai_client.py` and `gemini_client.py` were deleted in langchain-foundation_20261116. Build LangChain models only via `_chat_model()` (fresh per call, `max_retries=0`), never as module-level singletons, and never import the `langchain` umbrella package in `app/`. Sync callers use `generate_structured_sync`, never `asyncio.run`: langchain-openai caches its async httpx client process-wide.
- **`if exc.response` on a `requests.Response`.** It is falsy for 4xx/5xx, so use `is not None`.
- **Using `str.format` on prompt or document text.** Braces in retrieved content would break it. Use `_fill`.
- **Reading settings once at import** for values that Moodle changes at runtime. Call `get_settings()` per request.
- **Logging request bodies, headers or provider keys.**
