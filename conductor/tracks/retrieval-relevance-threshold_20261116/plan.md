# Plan: Retrieval Relevance Threshold

- [x] **T1** Calibrate against the live index (read-only): 51 questions, on-topic, cross-course and off-topic → 0.70 for `text-embedding-3-small`.
- [x] **T2** In `config.py`, add `retrieval_max_distance: float | None`, `CALIBRATED_MAX_DISTANCE` and `resolved_retrieval_max_distance`.
- [x] **T3** In `api/chat.py`, add `_filter_by_relevance` after the `retrieval_enabled` filter. It logs `chat.retrieval.filtered` and warns once for uncalibrated models.
- [x] **T4** Tests in `tests/test_relevance_threshold.py`; `conftest.py` pins the value to `0` for the fake embeddings.
- [x] **T5** Record DECISION-005, including the recalibration procedure.
