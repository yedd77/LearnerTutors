# Track Spec: Dependency Hygiene

## Goal
Reproducible installs, with runtime dependencies separated from the evaluation and dev tooling.

## Requirements
- Keep `requirements.txt` to what `app/` imports:
  - fastapi, uvicorn, chromadb, requests, httpx, google-genai, pydantic-settings, cryptography, pymupdf, python-docx, python-pptx, python-multipart, python-dotenv
- Create `requirements-eval.txt` (`-r requirements.txt` plus ragas, langchain, langchain-community, langchain-google-genai, langchain-ollama, pandas, rapidfuzz, **openai**).
- Give every evaluation dependency a compatible version range. Start from the versions installed in `.venv` (`pip freeze`).
- Create `requirements-dev.txt` (`-r requirements.txt` plus pytest). Coordinate with track 1: whichever lands second merges.
- Make sure the `.gitignore` excludes `storage/`, `.env` and `eval/output`/`eval/results` if they are not meant to be tracked. Verify the current state first.

## Acceptance Criteria
- In a fresh venv, `pip install -r requirements.txt` followed by `python -c "import app.main"` succeeds.
- In a fresh venv, `pip install -r requirements-eval.txt` followed by importing each `eval/*.py` module's dependencies succeeds.
- No dependency is unpinned (every line has a version range).

## Out of Scope
- Moving to pyproject/poetry/uv.
- Upgrading major versions.

## Technical Notes
- `eval/run_evaluation.py` imports `from openai import AsyncOpenAI, OpenAI`, but `openai` is not declared.
- `langchain-community<0.4.2` is pinned deliberately. Keep that pin.

## Dependencies
None. Can run in parallel with track 1.
