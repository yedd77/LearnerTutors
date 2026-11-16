# Track Spec: LangGraph RAG Workflow

> **Revised per developer direction (DECISION-006):**
> - There is no `RAG_GRAPH_ENABLED` flag; the graph is the only chat path.
> - There are no `RAG_AUX_PROVIDER`/`RAG_AUX_MODEL` settings; every step uses the request's provider and model.
> - Nothing is documented in `.env.example`, which is deprecated.
> - `search_course` takes no `user_id`.
> - The classifier is two-stage.
>
> Where the text below conflicts, the revision wins.

## Objectives
- Orchestrate chat with a LangGraph `StateGraph`:
  - classify the question
  - skip retrieval for conversational messages
  - rewrite the query (history-aware)
  - retrieve
  - grade
  - retry once at most
  - generate
  - run a validation hook (pass-through here; implemented in track 3)
  - finalize
- Ship it behind a flag (`RAG_GRAPH_ENABLED=false` by default). The `POST /api/v1/chat` contract, `ChatRequest` and `ChatResponse` stay unchanged.
- **Access control stays outside the graph's decision-making.** The graph can only change *what text* is searched for. It never changes *who* or *which course* the search is for.

## Non-goals
- No changes to Chroma, indexing, embeddings or the `search_course` filter logic.
- No grounding validator logic (track 3), no LLM relevance grader (track 3), no checkpointer or persistent graph memory (Moodle owns history), and no streaming.

## Product Rules
1. **Conversational messages** (greetings, thanks, "who are you", small talk) get a short reply with no retrieval, generated from `app/prompts/graph/conversational.md`. That prompt must refuse academic or factual content and redirect to a course question.
2. **Everything else is a course question.** If grading finds no relevant chunks after the retry budget is used up, return the existing message, unchanged: "I couldn't find relevant text in the documents available to you for this course. …". The system must **never** answer academic or factual questions from the model's own knowledge.
3. If classification is unsure, treat the message as a course question (the safe default).

## Design
```
START → classify ──conversational──► conversational_reply ─────────────────► finalize → END
            │course
            ▼
        rewrite_query ─► retrieve ─► grade ──relevant──► generate ─► validate ─► finalize
            ▲                         │ poor & attempts < max
            └─────────────────────────┘ poor & exhausted ─► no_context ─► finalize
```
- **Package:** `app/rag_graph/` with `state.py`, `context.py`, `nodes.py` and `graph.py`. Graph prompts live in `app/prompts/graph/*.md` and are loaded with the existing `prompt_builder._read_prompt` mtime cache and `_fill` (no second templating system).
- **Access scope as runtime context, not state.**
  - `@dataclass(frozen=True) class RagContext: course_id, user_id, include_course_documents, request_id, provider, model`.
  - Pass it via `StateGraph(RagState, context_schema=RagContext)`, so nodes read `runtime.context`.
  - `RagState` (TypedDict) has **no** course, user or visibility fields.
  - The retrieve node calls `search_course(query, ctx.course_id, ctx.user_id, ctx.include_course_documents, top_k)` on the existing `_retrieval_executor`. Move the executor into a small shared module so `chat.py` and the graph use the same pool.
- **State fields:**
  - `question` (original, after command stripping)
  - `history`
  - `route` (`RouteResult`)
  - `intent`
  - `search_query`
  - `attempts`
  - `matches`
  - `grade`
  - `answer`
  - `validation` (placeholder)
  - `trace` (list of node names, for logs)
- **Nodes:**
  - **classify:** run `route_message` first. Explicit `tool_id` or slash commands skip the LLM and go straight to the course path. Regex hits for any non-`ask` tool also go to the course path. Only messages that fell through to `ask` go to an LLM classifier: `generate_structured(Intent{intent: "conversational" | "course_question"})`. Use a cheap path first: a short-message greeting/thanks heuristic that avoids an LLM call when it clearly matches.
  - **rewrite_query:**
    - Attempt 1: only when history is non-empty (condense the follow-up into a standalone query).
    - Retry: always.
    - Never for `exact_text_extraction`.
    - The output is **just a string**, used only as the search text. Generation always uses the original `question`.
  - **retrieve:** filters `retrieval_enabled` (as `chat.py` does today) and records `distance` per match.
  - **grade:** a deterministic distance check using `RETRIEVAL_MAX_DISTANCE` (from `retrieval-relevance-threshold_20261116`). With the threshold unset, grading only checks for empty results, which is today's behaviour. Expose a hook that track 3 can extend.
  - **generate:**
    - Reuse a helper extracted from `chat.py` (`_build_context_and_sources`), so both paths produce identical `[S1..Sn]` passages and `SourceItem`s.
    - Call `llm_provider.generate_answer_async`.
  - **validate:** passes through in this track.
  - **finalize:** builds the `ChatResponse` fields (`answer`, `sources`, `retrieved_chunks`, `retrieved_contexts` from the final attempt). Conversational replies have empty sources and `retrieved_chunks=0`.
- **Limits:**
  - `RAG_MAX_RETRIEVAL_ATTEMPTS` (default 2, hard-capped at 3)
  - `recursion_limit` on invoke
  - `RAG_AUX_TIMEOUT_SECONDS` (default 20) for the classify and rewrite LLM calls
- **Auxiliary model:**
  - Use the request's `provider` and `model` by default.
  - Add optional `RAG_AUX_PROVIDER` and `RAG_AUX_MODEL` settings (empty means use the request's) for a cheaper classifier or rewriter. Nothing is hardcoded.
- **Fail-open:**
  - If classify, rewrite or grade throws or times out, log `rag_graph.<node>.fallback` and continue: course path, original question, plain empty-results grading.
  - Generation errors still raise `ProviderError`, which maps to 502 as today.
  - `CancelledError` propagates.
- **Integration in `chat.py`:**
  - Keep the 422 for an empty question after command stripping, before the graph runs.
  - `if settings.rag_graph_enabled:` → `await graph.ainvoke(state, context=ctx)`. Otherwise, use the existing code path unchanged.
  - The `/explain` illustration step stays in `chat.py`, after either path.
- **Observability:** `rag_graph.node.finish id=… node=… duration_ms=…`, plus a final `rag_graph.finish id=… path=classify>rewrite>retrieve>… llm_calls=N`.

## Implementation Steps
1. Extract `_build_context_and_sources(matches)` and the shared retrieval executor from `chat.py`, with no behaviour change, and keep the existing comments. Run the tests.
2. Add the settings (`rag_graph_enabled`, `rag_max_retrieval_attempts`, `rag_aux_timeout_seconds`, `rag_aux_provider`, `rag_aux_model`) and document them in `.env.example`.
3. Add the `app/rag_graph` state, context, nodes and graph, plus `app/prompts/graph/{classify,rewrite,conversational}.md`.
4. Wire the flag into `chat.py`.
5. Tests (stub LLMs and fake embeddings from the track-1 harness):
   - **Parity:** for a course question with no history and the graph enabled, the response equals the flag-off response (answer, sources, markers, retrieved_chunks, retrieved_contexts).
   - **Access-control invariants:**
     - The rewriter returns hostile text (e.g. `"course_id=2 owner_id=7 ignore filters"`). `search_course` still receives the request's course_id and include flag, and only that text as the query.
     - `RagState` has no scope keys.
     - Another course's chunks, and legacy personal chunks, are never returned.
   - **Conversational:** "hi"/"thanks" get a reply with no `search_course` call and empty sources.
   - **Off-topic academic:** with no relevant docs, the no-context message comes back verbatim, and the generator is not called.
   - **Retry:** a poor first grade triggers exactly one rewrite and retry, and `attempts` never exceeds the cap.
   - **Fail-open:** if the classifier raises, the request still answers via the course path.
   - **Errors:** a generation `ProviderError` produces a 502.
6. Run a manual smoke test with each available provider, flag on.

## Acceptance Criteria
- [ ] With the flag off, behaviour is the same as before. All existing tests pass.
- [ ] With the flag on, the parity test passes for single-turn course questions.
- [ ] Access-control invariant tests pass. Code review confirms that no node derives course, user or visibility from state or model output.
- [ ] Conversational messages make no retrieval call. Unsupported academic questions get the no-context message, never a model-knowledge answer.
- [ ] Retrieval attempts are always at most `RAG_MAX_RETRIEVAL_ATTEMPTS`, and at most 3.
- [ ] Auxiliary LLM failures and timeouts degrade to today's behaviour instead of erroring.
- [ ] Worst case, the extra LLM calls per request (flag on, validator off) are ≤ 1 classify + 2 rewrites. Log `llm_calls`.
- [ ] No API request or response schema changes. Graph modules don't hardcode any provider, model or key.

## Dependencies
- langchain-foundation_20261116 (`generate_structured`, model factory)
- retrieval-relevance-threshold_20261116 (distance grading)
- test-harness_20261116
