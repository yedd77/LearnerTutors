# Product Guidelines

Conventions derived from the existing code and prompts. New work should follow them.

## Answer Behaviour (product voice)
- Ground every answer in retrieved course material. If nothing relevant is retrieved, return the standard "couldn't find relevant text…" message instead of guessing.
- Cite with `[S1]…[Sn]` markers that map to the `sources[]` in the response. Sources are de-duplicated by (document, page).
- Answers are CommonMark Markdown (see `app/prompts/core/answer_format.md`).
- Tone: a clear, supportive tutor, defined in `app/prompts/core/instructions.md`.
- Tool-specific output shapes (exam, quiz, flashcards and so on) live in `app/prompts/tools/*.md`. Change behaviour there, not in Python.

## API Conventions
- All routers mount under `/api/v1` and depend on `RequireApiKey` (`X-RAG-API-Key`). The only exception is signed illustration URLs.
- Error mapping:
  - validation → 422
  - unsupported type → 415
  - too large → 413
  - course conflict → 409
  - provider or upstream failure (`ProviderError`, `EmbeddingError`) → 502
  - unexpected → 500
- Never return or log provider API keys. Admin reads expose only `*_configured` booleans.
- Trust `course_id`/`user_id` from Moodle, but always enforce them in Chroma `where` filters.

## Coding Conventions
- Read configuration only through `app.config.get_settings()`. It is cached and invalidated by the runtime-config mtime. Don't cache settings at module level for values that Moodle can change at runtime.
- Logging uses structured event names with `key=value` pairs and timings, e.g. `chat.retrieval.finish id=%s chunks=%s duration_ms=%.2f`. Include the request ID where one is available.
- Keep synchronous Chroma and embedding work off the event loop (the dedicated `ThreadPoolExecutor` in `api/chat.py`, or `asyncio.to_thread`).
- Prompt templates use `{context}`, `{history}` and `{question}` placeholders, filled by `prompt_builder._fill`. Never use `str.format` on prompt or document text.
- Provider integrations raise a domain error (`ProviderError` / `EmbeddingError`) that wraps the upstream error and keeps at most 1000 characters of the response body.
- Write the runtime config atomically (temp file + `replace`) under a lock.
- Naming: snake_case modules and functions; `*Request`/`*Response` Pydantic models.

## Accessibility & UX
The UI lives in Moodle. The backend's job is to return well-formed Markdown, stable source metadata (filename, page, excerpt ≤ 350 chars), and actionable error messages that Moodle can show to users.
