# Project Status

**Last Updated**: 2026-11-16
**Project**: LearnerTutors — Moodle RAG Assistant Backend

## Current Focus
Sprint: Build a safety net (tests, clean dependencies) and pay down the riskiest technical debt, so that retrieval quality improvements can ship with confidence.
Next Track: test-harness_20261116 (dependency-hygiene_20261116 can run in parallel)

## Sprint Overview
- **Total Tracks**: 6
- **Critical**: 1 | **Important**: 3 | **Nice-to-have**: 2

## Track Summary
1. Test Harness & Core Coverage — offline pytest suite for auth, retrieval isolation, routing, prompts, admin config and the documents API [new]
2. Dependency Hygiene — split runtime, eval and dev requirements; declare `openai`; add version ranges [new]
3. Provider Code Consolidation — remove the dead `openai_client`/`gemini_client` modules and dedupe `llm_provider.py` [new]
4. Retrieval Relevance Threshold — configurable cosine-distance cutoff that sends off-topic questions to the no-context path [new]
5. FastAPI Lifespan Migration — replace `on_event("startup")`, shut down the retrieval executor [new]
6. Docs Refresh — add a README and fix the stale `structure.md` [new]

## Recent Completions
(none)

## System Health
- Conductor v3 initialized
- orchestrator-supaconductor: enabled
- PRD: generated
- Sprint: 6 tracks
