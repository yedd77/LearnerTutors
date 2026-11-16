# Track Spec: Docs Refresh

## Goal
Up-to-date, accurate developer documentation for setting up, running, testing and evaluating the backend.

## Requirements
- `README.md`:
  - purpose and Moodle relationship
  - prerequisites
  - venv + `pip install -r requirements*.txt`
  - `.env` setup (`RAG_API_KEY`, `RUNTIME_CONFIG_ENCRYPTION_KEY` generation, embedding provider)
  - running uvicorn
  - `/health` and `/ready`
  - running the tests
  - the three-step eval pipeline
  - a link to `docs/PROVIDER_CREDENTIALS.md`
- `structure.md`:
  - replace the `ollama_client.py` references with `llm_provider.py`, `embedding_provider.py`, `illustrations.py` and `suggestion_generator.py`
  - add `api/admin.py` and `api/illustrations.py`
  - update both request-flow diagrams
  - add the runtime config flow
  - remove the duplicated informal list at the bottom of the file
- Mention that changing the embedding provider or model switches Chroma collections and requires re-indexing.

## Acceptance Criteria
- Every command in the README runs as written on a clean checkout (verified manually).
- `structure.md` doesn't reference any file that no longer exists.

## Out of Scope
- Moodle plugin documentation and API reference generation (FastAPI `/docs` already covers that).

## Technical Notes
- If `CLAUDE.md` is present at the repo root, keep it consistent with these docs.

## Dependencies
- langchain-foundation_20261116 (so the docs describe the final module layout; it supersedes provider-consolidation)
- Once langgraph-rag-workflow_20261116 lands, also document `app/rag_graph/` and its feature flags.
