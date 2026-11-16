# Decision Log

Technical and business decisions made during development.

## Format

### DECISION-XXX: [Title]
- **Date**: YYYY-MM-DD
- **Track**: track-id
- **Decision**: What was decided
- **Rationale**: Why this decision was made
- **Alternatives**: What else was considered
- **Impact**: Effects on architecture/product/business

---

### DECISION-001: Integrate LangChain/LangGraph incrementally behind existing interfaces
- **Date**: 2026-11-16
- **Track**: langchain-foundation_20261116, langgraph-rag-workflow_20261116, adaptive-retrieval-eval_20261116
- **Decision**:
  - LangChain chat models go behind `llm_provider.py`, which remains the single provider abstraction. The rollout uses an `LLM_BACKEND` switch.
  - LangChain is **not** used for embeddings, the vector store, loaders or prompt templates.
  - LangGraph orchestrates chat behind `RAG_GRAPH_ENABLED`.
  - The access scope (course, user, visibility) is passed as immutable runtime context, never as graph state.
  - The grounding validator is opt-in (`RAG_VALIDATION_MODE=off` by default).
  - Conversational messages get short ungrounded replies. Academic questions without relevant course content get the existing no-context message, never a model-knowledge answer.
  - `provider-consolidation_20261116` is superseded by `langchain-foundation_20261116`, because both rewrite the same functions.
- **Rationale**:
  - The user asked for a gradual rollout that keeps the FastAPI, Chroma and Moodle architecture and the configurable providers.
  - Wrapping embeddings or Chroma would risk silently changing vectors or weakening the access filter, and would add no benefit.
  - Feature flags allow parity testing and rollback.
- **Alternatives**:
  - Replace `llm_provider.py` outright with LangChain (rejected: a big-bang change).
  - `langchain-chroma` retriever (rejected: it adds a layer between the access filter and the data).
  - `ChatPromptTemplate` migration (rejected: a duplicate templating system, and brace-handling risk).
  - Always-on validator (rejected: latency and cost).
- **Impact**:
  - New `app/rag_graph/` package and `app/prompts/graph/` prompts.
  - New settings for the backend switch, graph, validation and thresholds.
  - Explicit declarations for `langchain-core`, `langchain-openai` and `langgraph`.
  - LangSmith tracing is forced off by default.

---

### DECISION-002: Pin discovered app bugs as strict xfails instead of fixing them inside the test-harness track
- **Date**: 2026-11-16
- **Track**: test-harness_20261116
- **Decision**: Bugs found while writing tests (ERR-001 `_fill`, ERR-002 single-clause `$or` in `search_course`) are recorded in `knowledge/errors.json` and pinned with `xfail(strict=True)` tests that assert the *correct* behaviour. Application code was not changed.
- **Rationale**: The track spec forbids refactoring app code. Strict xfails keep the suite green today, document the intended behaviour, and fail loudly (XPASS) the moment someone fixes the bug, forcing removal of the marker.
- **Alternatives**: Fix in place (rejected: out of scope, and `search_course` is the access-control choke point, so its change deserves its own reviewed commit); skip the tests (rejected: hides the bug).
- **Impact**: ERR-002 should be fixed before the LangGraph track, because personal-documents-only mode is unusable until then.

---

### DECISION-003: Remove personal (student-owned) document uploads
- **Date**: 2026-11-16
- **Track**: (direct change requested by the developer; resolves ERR-002)
- **Decision**: The backend supports course-wide documents only.
  - `POST /documents/index` requires `visibility=course`. `personal`, any other value, **or an omitted field** returns 400 and indexes nothing.
  - `search_course` filters on `course_id` AND `retrieval_enabled` AND `visibility == "course"`. It no longer takes `user_id`.
  - `include_course_documents=false` returns no context (the standard no-context message) without querying Chroma.
  - `owner_id` is still required and stored, as a record of who uploaded the document. It plays no part in retrieval.
- **Rationale**: The developer requested removing the feature. This also removes the single-clause `$or` that caused ERR-002.
  - Rejecting an omitted `visibility` is fail-closed. The old default was `personal`, so treating a missing value as `course` could publish a student's file to the whole course if the Moodle plugin still sends student uploads without the field.
- **Alternatives**:
  - Default an omitted visibility to `course` (rejected: possible privacy leak).
  - Ignore `include_course_documents` (rejected: it would return course documents when Moodle explicitly asked for none).
  - Delete existing personal chunks automatically (rejected: destructive; the Moodle side still has records for them).
- **Impact**:
  - **API contract change:** uploads without `visibility=course` now fail with 400.
  - Existing personal chunks stay in Chroma but are never retrieved. They can be listed via `get_retrieval_report()` (visibility `personal`) and removed via `DELETE /documents/{id}?course_id=`.
  - The Moodle plugin (separate repo, not changed) must stop offering student uploads, or students will see 400 errors.

---

### DECISION-004: LangChain is the only generation path; no backend switch in .env
- **Date**: 2026-11-16
- **Track**: langchain-foundation_20261116
- **Decision**: The `llm_backend` setting (spec steps 4 and 10) and the native HTTP/SDK generation path were removed. `llm_provider.py` always uses LangChain chat models. This replaces an earlier draft of this entry that kept `native` as the default.
- **Rationale**: Per developer direction, provider configuration is per request, not per environment. Moodle sends the provider and model with each request and pushes keys through `POST /admin/config`, and `.env.example` is deprecated. A `.env` switch would be unset on real deployments, so LangChain would never run. Each call builds a new model from `get_settings()`, so switching provider at runtime (e.g. Ollama `qwen2.5:7b-instruct` to Gemini `gemini-4-argon`) needs no restart and no config change. A test covers exactly this switch through the admin and chat endpoints.
- **Alternatives**: Keep the native path for one release behind an env switch (rejected: it doesn't fit the deployment model, and rollback is a git revert).
- **Impact**:
  - Only Ollama has been smoke-tested live. OpenAI and Gemini are covered by offline tests. Run one real chat and one suggestion request with each before relying on them in production.
  - `LANGSMITH_TRACING` still defaults to off and needs no `.env` entry.

