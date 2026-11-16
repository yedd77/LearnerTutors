# Project Status

**Last Updated**: 2026-11-16
**Project**: LearnerTutors — Moodle RAG Assistant Backend

## Current Focus
Sprint: Build a safety net (tests, clean dependencies) and pay down the riskiest technical debt, so that retrieval quality improvements can ship with confidence.
Next Track: langchain-foundation_20261116 (test-harness and dependency-hygiene implemented, awaiting evaluation; ERR-002 resolved)

## Sprint Overview
- **Total Tracks**: 9 (8 active, 1 superseded)
- **Critical**: 1 | **Important**: 5 | **Nice-to-have**: 2

## LangChain / LangGraph Initiative (DECISION-001)
Path: test-harness + dependency-hygiene → **langchain-foundation** → (+ retrieval-relevance-threshold) → **langgraph-rag-workflow** → **adaptive-retrieval-eval**

## Track Summary
1. Test Harness & Core Coverage — offline pytest suite for auth, retrieval isolation, routing, prompts, admin config and the documents API [implemented: 245 passed, 5 xfailed; 2 app bugs found]
2. Dependency Hygiene — split runtime, eval and dev requirements; declare `openai`; add version ranges [implemented: verified in fresh venvs]
3. ~~Provider Code Consolidation~~ — [superseded by LangChain Foundation]
4. Retrieval Relevance Threshold — configurable cosine-distance cutoff that sends off-topic questions to the no-context path [new]
5. FastAPI Lifespan Migration — replace `on_event("startup")`, shut down the retrieval executor [new]
6. Docs Refresh — add a README and fix the stale `structure.md` [new]
7. LangChain Foundation & Provider Integration — LangChain chat models behind `llm_provider.py` (`LLM_BACKEND` switch), `generate_structured`, tracing off, dead-code cleanup [new]
8. LangGraph RAG Workflow — flagged graph: classify → rewrite → retrieve → grade → retry (≤ cap) → generate → finalize; scope passed as immutable context [new]
9. Evaluation, Grounding Validation & Adaptive Retrieval — opt-in validator, marginal-only LLM grader, calibrated thresholds, baseline-vs-graph RAGAS comparison [new]

## Recent Completions
(none)

## System Health
- Conductor v3 initialized
- orchestrator-supaconductor: enabled
- PRD: generated
- Sprint: 6 tracks
