# Plan: Dependency Hygiene

Spec: `spec.md`. Scope: requirements files only. No application code changes. No version changes to existing runtime lines beyond adding the two missing ranges.

## Evidence gathered (2026-11-16)
- `app/` imports only: fastapi, pydantic(+settings), chromadb, cryptography, docx, fitz, pptx, google-genai, httpx, requests, dotenv. Nothing in `app/` imports langchain, ragas, pandas or rapidfuzz.
- `eval/` imports: ragas, openai, pandas, langchain_core, langchain_community, langchain_ollama, requests, dotenv, docx, pptx.
- `ragas` 0.4.3 hard-requires `openai`, `langchain`, `langchain-community`, `langchain-core` and `langchain-openai`, so `openai` is installed transitively today. It is only a *declaration* gap.
- `rapidfuzz` and `langchain-google-genai` are required by nothing and imported nowhere in the repo.
- `.venv` has `cryptography` 50.0.2, but `requirements.txt` says `<46.0` (drift; `pip check` is clean because the cap is only in the requirements file).
- `.gitignore` already covers `storage/`, `.env`, `eval/output`, `eval/results`, `eval/cache`.

## DAG
```
T1 rewrite requirements.txt ─┬─► T3 fresh-venv runtime check ──► T4 test suite in that venv
T2 requirements-eval.txt ────┴─► T5 fresh-venv eval check
                                                                 T6 verify + bookkeeping
```

## Tasks
- [x] **T1** `requirements.txt`: only what `app/` needs, plus the two missing ranges (`python-dotenv`, `python-multipart`).
- [x] **T2** `requirements-eval.txt`: `-r requirements.txt` plus eval tooling with version ranges based on the installed versions; `requirements-dev.txt` already exists (created in the test-harness track).
- [x] **T3** Fresh venv outside the repo, `pip install -r requirements.txt`, `python -c "import app.main"`, `pip check`.
- [x] **T4** In that same venv, `pip install -r requirements-dev.txt` and run the full test suite.
- [x] **T5** Second fresh venv, `pip install -r requirements-eval.txt`, execute every `eval/*.py` module's import statements, `pip check`.
- [x] **T6** Update bookkeeping and report.

## Acceptance (from spec.md)
- [x] Fresh venv: `pip install -r requirements.txt` then `import app.main` succeeds. `pip check` is clean; no langchain/ragas/pandas/openai installed; the full suite in that venv gives 254 passed, 1 xfailed.
- [x] Fresh venv: `pip install -r requirements-eval.txt` then every `eval/*.py` module's imports succeed (19/17/12 top-level imports). `pip check` is clean.
- [x] No dependency is unpinned (every line has a version range; verified by grep).

## Result (2026-11-16)
- All acceptance criteria are met; evidence is above. Both fresh venvs were built from the system Python 3.12.8, outside the repo.
- **Ranges, not locks.** The fresh installs resolved newer versions than `.venv` (fastapi 0.163.1, ragas 0.4.4, langchain-core 1.8.1, pandas 3.1.1), and tests pass on them. Exact reproducibility would need a lock or constraints file, which the spec puts out of scope.
- **`.venv` drift:** the dev `.venv` has cryptography 50.0.2, outside the declared `<46.0`. The fresh venv got 45.0.7 and passes. `.venv` was left unchanged.
- **Follow-ups (not done):** `fitz` deprecation warning from PyMuPDF (switch to `import pymupdf`); decide whether to drop the unused `langchain`, `langchain-google-genai` and `rapidfuzz`; the README must say to use `requirements-eval.txt` for evaluation (docs-refresh track); the langchain-foundation track adds `langchain-core`, `langchain-openai` and `langgraph` to the runtime file.
- Independent evaluation agent: not run.
