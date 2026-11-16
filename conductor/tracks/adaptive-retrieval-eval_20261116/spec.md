# Track Spec: Evaluation, Grounding Validation & Adaptive Retrieval

## Objectives
- Add an **opt-in** grounding and relevance validator to the graph's `validate` node. It runs only for selected workflows, or when retrieval quality is low, never on every response by default.
- Make retrieval more adaptive. The thresholds come from measurements, not guesses.
- Extend the RAGAS evaluation pipeline to compare the graph against the baseline on quality, refusal correctness and latency.

## Non-goals
- No changes to the API schema, to access control, or to embedding or indexing.
- No hybrid or BM25 search, no re-ranking models, and no new vector stores (revisit later if the evaluation justifies them).

## Design

### Grounding validator (`validate` node)
- Make a structured call through `llm_provider.generate_structured` with the schema `Grounding{grounded: bool, relevant: bool, unsupported_claims: list[str]}`. The prompt is `app/prompts/graph/validate.md`. The validator sees only the final passages, the question and the answer.
- **Trigger policy** (settings):
  - `RAG_VALIDATION_MODE = off | low_quality | tools | always`, default `off`.
  - `low_quality` runs only when the grade was marginal: the best distance falls in `[RAG_MARGINAL_DISTANCE, RETRIEVAL_MAX_DISTANCE]`, or a retry was needed.
  - `tools` runs for the tool IDs listed in `RAG_VALIDATION_TOOLS` (e.g. `exam_generation,practice_quiz`).
  - `always` runs for every course answer, intended for evaluation runs.
- **On failure:** regenerate once with a stricter instruction appended (`app/prompts/graph/regenerate_strict.md`). If it still fails, apply `RAG_VALIDATION_ON_FAIL`:
  - `annotate` (default): add a short caveat that parts may not be fully supported by the course materials.
  - `refuse`: return the no-context message.
- **Fail-open:** a validator error or timeout (`RAG_AUX_TIMEOUT_SECONDS`) returns the unvalidated answer and logs `rag_graph.validate.fallback`.
- **Cost:** the validator adds at most 1 call, plus 1 regeneration plus 1 re-validation, and only when it is triggered. Log `validated=true/false` and `llm_calls`.

### Adaptive retrieval
- **Optional LLM relevance grader** (`RAG_LLM_GRADER=false` by default). It runs only when the distance grade is marginal, so clear hits and clear misses stay deterministic.
- **Retry broadening:** on a retry, use the rewritten query and `top_k × RAG_RETRY_TOPK_MULTIPLIER` (default 1.5, capped at the existing 20 cap in `search_course`).
- **Calibrated thresholds:** document `RETRIEVAL_MAX_DISTANCE` and `RAG_MARGINAL_DISTANCE` per embedding model. Use the evaluation dataset to derive them, and record the chosen values in decision-log.md.

### Evaluation
- `eval/run_rag_response.py`:
  - Add a `--label` argument (e.g. `baseline` / `graph`) and write it to the output CSV.
  - Record wall-clock latency per row.
- **Graph trace header:** `chat.py` adds an `X-RAG-Trace` response header (node path, `llm_calls`, attempts, validated) **only when `APP_ENV != production`**. Headers don't change the JSON contract. `run_rag_response.py` records the header when it is present.
- **Dataset additions** (new CSV alongside the generated one, hand-curated):
  - conversational messages (expect a short reply and no sources)
  - off-topic academic questions (expect the no-context message)
  - multi-turn follow-ups with history (expect correct retrieval)
- **`eval/compare_runs.py`** (new) produces a side-by-side table per label:
  - RAGAS faithfulness, answer relevancy, context precision and context recall
  - refusal accuracy on the off-topic set
  - conversational correctness
  - latency p50/p95
  - mean LLM calls
- Write the results to `eval/results/` with the existing naming conventions.

## Implementation Steps
1. Add the settings and `.env.example` docs: `rag_validation_mode`, `rag_validation_tools`, `rag_validation_on_fail`, `rag_marginal_distance`, `rag_llm_grader`, `rag_retry_topk_multiplier`.
2. Add the validator node logic and the prompts, plus the conditional edge `validate → regenerate → validate (once) → finalize`.
3. Add the optional LLM grader in `grade`, and top_k broadening in `retrieve` on retries.
4. Add the trace header (non-production only).
5. Make the evaluation changes: `--label`, latency and trace capture, curated datasets, `compare_runs.py`.
6. Run the baseline (graph off) and graph runs (validation off, then `low_quality`) on the same dataset and course. Calibrate the thresholds, and record the results and decisions in decision-log.md.
7. Tests:
   - Validator trigger matrix: off, low_quality with a marginal versus clear grade, tools, always.
   - The fail path does exactly one regeneration, and then annotate or refuse.
   - A validator exception fails open.
   - The grader runs only on marginal grades.
   - The top_k multiplier respects the cap.
   - The trace header is absent when `APP_ENV=production`.

## Acceptance Criteria
- [ ] With `RAG_VALIDATION_MODE=off` (the default), there are no extra LLM calls versus track 2. This is verified by a test that counts calls.
- [ ] Each validation mode triggers exactly as specified, and failure handling never exceeds one regeneration.
- [ ] The off-topic academic set has 100% refusal accuracy (the no-context message) with the graph on.
- [ ] The conversational set gets no-retrieval replies, and the replies contain no academic content.
- [ ] On the shared dataset, the graph run's faithfulness and context precision are ≥ baseline. Any regression is documented with its cause.
- [ ] The latency p95 and mean LLM calls for each configuration are reported in `eval/results/`, and a recommended default configuration is recorded in decision-log.md.
- [ ] Thresholds are calibrated and documented per embedding model. No values are hardcoded beyond the documented defaults.
- [ ] The API JSON schema is unchanged, and the trace header appears only outside production.

## Dependencies
- langgraph-rag-workflow_20261116
- dependency-hygiene_20261116 (eval requirements, including the `openai` used by `run_evaluation.py`)
