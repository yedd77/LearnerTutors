# Product Requirements Document

**Project**: LearnerTutors — Moodle RAG Assistant Backend
**Generated**: 2026-11-16
**Source**: Project analysis + product definition (`product.md`, `tech-stack.md`)

## 1. Product Overview

### Vision
A course-grounded AI study assistant for Moodle that answers and generates study material **only** from course and user documents, with citations.

### Current State
A working FastAPI backend (v0.2.0) that:
- indexes documents into ChromaDB
- serves grounded chat with nine prompt tools
- generates starter suggestions and `/explain` illustrations
- accepts provider, model and key configuration from Moodle at runtime

It has an offline RAGAS evaluation pipeline. It has no automated tests, no lint/CI, and some leftover legacy code.

### Tech Stack
- Python 3.12, FastAPI/uvicorn, Pydantic v2
- ChromaDB
- OpenAI, Gemini and Ollama providers
- PyMuPDF, python-docx, python-pptx
- Fernet secrets
- RAGAS/LangChain for evaluation

See `tech-stack.md` for details.

## 2. Architecture Overview

```text
Moodle plugin ──X-RAG-API-Key──▶ FastAPI (app/main.py, /api/v1)
  admin.py      POST /admin/config ──▶ storage/runtime_config.json (Fernet-encrypted keys)
                                       ▲ read by config.get_settings() (mtime-invalidated cache)
  documents.py  upload ─▶ document_parser ─▶ chunker ─▶ vector_store.index_document
                                                      └▶ embedding_provider.embed_texts ─▶ Chroma
  chat.py       prompt_router ─▶ vector_store.search_course (course/enabled filter, course docs only)
                ─▶ [S1..Sn] passages + SourceItems ─▶ prompt_builder (core + tool prompt)
                ─▶ llm_provider.generate_answer_async ─▶ (optional) illustrations
  illustrations.py  GET signed URL ─▶ storage/illustrations/
eval/  generate_dataset ─▶ run_rag_response (HTTP) ─▶ run_evaluation (RAGAS)
```

- The Chroma collection name is derived from a hash of the embedding provider, model and dimension, which isolates each vector space.
- Synchronous retrieval runs on a dedicated `ThreadPoolExecutor` (`RETRIEVAL_WORKERS`).
- On startup, Chroma is warmed and the `retrieval_enabled` metadata migration runs.

## 3. Current Features
- Grounded chat with history, source markers and de-duplicated sources
- Nine prompt tools, routed by slash command, rules or an explicit `tool_id` (no LLM classifier)
- PDF, DOCX, PPTX, TXT and MD indexing with page/slide numbers; course-wide documents only (personal uploads removed, DECISION-003); per-document retrieval toggle; re-index and delete; 409 on course conflict
- Document starter suggestions (batch and single-slot)
- `/explain` illustrations (OpenAI or Gemini) behind HMAC-signed, expiring URLs
- Runtime provider, model and key configuration from Moodle, with separate chat and image keys and an option to reuse the chat key
- `/health` and `/ready`, request-ID timing logs, API docs disabled in production
- RAGAS evaluation pipeline

## 4. Requirements & User Stories
- **R1:** As a student, I get answers built only from documents I'm allowed to see in this course, with citations. *Must be verifiable by automated tests.*
- **R2:** As a student, when my question is unrelated to course material, I'm told so instead of getting a loosely grounded answer.
- **R3:** As an admin, I can switch the chat provider or model in Moodle and it takes effect immediately and safely.
- **R4:** As a developer, I can change the code with confidence, because a fast test suite runs without network access or real provider keys.
- **R5:** As a developer, I can install the service and the evaluation tooling reproducibly and follow up-to-date docs.

## 5. Gaps & Opportunities
- 🔴 **No automated tests.** Access-control filters, auth, config encryption and routing are unverified (blocks R1, R4).
- ✅ **Duplicated provider code.** Resolved in langchain-foundation_20261116. The native branches share request builders, and the dead `openai_client.py` and `gemini_client.py` modules were deleted.
- 🟡 **No relevance threshold.** Any nearest chunk is used as context, however distant (R2).
- 🟡 **Dependency hygiene.** Eval imports `openai`, which is undeclared; `ragas` and `langchain` are unpinned; runtime and eval dependencies are mixed (R5).
- 🟢 **Deprecated startup hook.** `@app.on_event("startup")` should be replaced with a lifespan handler, and the retrieval executor should shut down cleanly.
- 🟢 **Stale docs.** `structure.md` still references `ollama_client.py`, and there is no README (R5).
- ⚪ *Later:* OCR for scanned PDFs, semantic chunking, async/background indexing, and separating past papers. These are deferred from this sprint.

## 6. Development Sprint

### Sprint Goal
Build a safety net (tests, clean dependencies) and pay down the riskiest technical debt, so that retrieval quality improvements can ship with confidence.

### Tracks (ordered by priority and dependency)

| # | Track | Type | Priority | Depends On | Est. Complexity |
|---|-------|------|----------|------------|-----------------|
| 1 | Test Harness & Core Coverage | infrastructure | 🔴 | — | M |
| 2 | Dependency Hygiene | infrastructure | 🟡 | — | S |
| 3 | Provider Code Consolidation | refactor | 🟡 | 1 | M |
| 4 | Retrieval Relevance Threshold | feature | 🟡 | 1 | S |
| 5 | FastAPI Lifespan Migration | refactor | 🟢 | 1 | S |
| 6 | Docs Refresh | refactor | 🟢 | 3 | S |

### Dependency Graph
```text
[1 test-harness] ──┬──▶ [3 provider-consolidation] ──▶ [6 docs-refresh]
                   ├──▶ [4 retrieval-relevance-threshold]
                   └──▶ [5 fastapi-lifespan]
[2 dependency-hygiene]   (independent, can run in parallel with 1)
```

### Extension: LangChain / LangGraph Initiative (added 2026-11-16, DECISION-001)

| # | Track | Type | Priority | Depends On | Est. Complexity |
|---|-------|------|----------|------------|-----------------|
| 7 | LangChain Foundation & Provider Integration (supersedes #3) | refactor | 🟡 | 1, 2 | L |
| 8 | LangGraph RAG Workflow | feature | 🟡 | 7, 4, 1 | L |
| 9 | Evaluation, Grounding Validation & Adaptive Retrieval | feature | 🟡 | 8, 2 | L |

```text
[1 test-harness] ─┐
[2 dep-hygiene] ──┴─▶ [7 langchain-foundation] ─┬─▶ [8 langgraph-rag-workflow] ─▶ [9 adaptive-retrieval-eval]
[4 relevance-threshold] ────────────────────────┘
[7] ─▶ [6 docs-refresh]
```

## 7. Quality Baseline
- **Test coverage:** 0% (no test suite).
- **Known issues:** 6 gaps listed above. No TODO/FIXME markers in the code.
- **Technical debt:** moderate. The main items are duplicated provider logic, two dead modules, a deprecated FastAPI startup API, a stale structure doc and unpinned evaluation dependencies. The core architecture (config, retrieval isolation, prompt system) is sound.
