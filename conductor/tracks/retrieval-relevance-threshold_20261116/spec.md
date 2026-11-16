# Track Spec: Retrieval Relevance Threshold

## Goal
Questions unrelated to the course material get the existing "couldn't find relevant text" response, instead of an answer grounded in distant chunks.

## Requirements
- Add a setting, `RETRIEVAL_MAX_DISTANCE`, to `Settings`. *(Revised per developer direction, DECISION-005.)* When it is unset, the calibrated default for the active embedding model applies (0.70 for `text-embedding-3-small`); uncalibrated models are not filtered. `0` disables it. `.env.example` is deprecated, so it isn't documented there.
- After `search_course`, drop matches whose cosine `distance` is greater than the threshold. Do this in `api/chat.py`, next to the existing `retrieval_enabled` filter, or in `search_course` itself (pick one and document the choice in decision-log.md).
- Log the number of chunks filtered out (`chat.retrieval.filtered id=… dropped=…`).
- Include `distance` in the logs, not in the API response.
- Document how to calibrate the threshold. Thresholds differ by embedding model, so mention running the eval pipeline with and without the threshold.

## Acceptance Criteria
- Tests: with the threshold set, a fake embedding far from every chunk returns `retrieved_chunks=0` and the no-context answer; a near match is still answered.
- With the threshold set to `0`, behaviour is the same as before (the existing tests pass). When it is unset, the calibrated default applies.

## Out of Scope
- Re-ranking, hybrid search, or per-tool thresholds.

## Technical Notes
- The collection uses `hnsw:space=cosine`, so distance = 1 − cosine similarity.
- `search_course` already returns `distance` per row.

## Dependencies
- test-harness_20261116
