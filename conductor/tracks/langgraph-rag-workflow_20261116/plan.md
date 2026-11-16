# Plan: LangGraph RAG Workflow

- [x] **T1** Extract `app/services/retrieval.py` (executor, `enabled_only`, `filter_by_relevance`, `build_context_and_sources`, `NO_CONTEXT_ANSWER`) from `chat.py`, keeping the existing comments.
- [x] **T2** Add settings `rag_max_retrieval_attempts=2` (cap 3) and `rag_aux_timeout_seconds=20`, plus `llm_provider.generate_messages_async`.
- [x] **T3** Add `app/rag_graph/{context,state,nodes,graph}.py` and `app/prompts/graph/{classify,rewrite,conversational}.md`.
- [x] **T4** `chat.py` runs the graph. The 422 check for an empty question and the illustration step stay in `chat.py`.
- [x] **T5** `tests/test_rag_graph.py`: classification, conversational path, retries and the attempt cap, fail-open behaviour, the 502 path, access-control invariants, cancellation and trace. The existing chat tests act as the parity suite.
- [x] **T6** Live smoke tests on Ollama `qwen2.5:7b-instruct` and `qwen3:1.7b`.
