# Plan: Docs Refresh

- [x] **T1** Add `README.md`: purpose and the Moodle relationship, prerequisites, venv and installing the three requirement files, a minimal `.env` (`.env.example` is deprecated), the optional settings table, uvicorn, `/health` and `/ready`, tests, the three-step eval pipeline with a cost note, and links.
- [x] **T2** Rewrite `structure.md` for the current layout:
  - `llm_provider`, `embedding_provider`, `retrieval`, `illustrations`, `suggestion_generator`, the `admin` and `illustrations` routers, and `app/rag_graph/` with its diagram;
  - the security model, the indexing, chat and runtime-config flows, and the embedding re-index note;
  - remove the duplicated informal list.
- [x] **T3** Fix the eval bug found while verifying the README: `eval/run_rag_response.py` omitted the required `provider`/`model`, so every `/chat` request returned 422. Added `--provider`/`--model`, which default to the model selected in Moodle.
- [x] **T4** Verify the commands:
  - the secret generators run;
  - `pip install --dry-run` resolves all three requirement files;
  - `uvicorn app.main:app` starts (temporary Chroma), `/health` and `/ready` return 200, and an unauthenticated `/chat` returns 401;
  - `pytest` passes, `run_evaluation.py --help` and `run_rag_response.py --help` work, and the eval imports load;
  - every file referenced in `structure.md` exists.
  - Not run: the eval pipeline itself (step 2 makes paid calls with the current OpenAI embeddings), and a fresh clone with a new venv.
- [ ] `CLAUDE.md` is untracked and changes only on request, so it was left unchanged. Outdated items were reported to the developer.
