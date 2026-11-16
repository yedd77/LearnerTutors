# Evaluation Report: langchain-foundation_20261116

> **Revision (developer direction):** The `llm_backend` switch and the native path were removed, and LangChain is now the only generation path (DECISION-004). Provider and model come from Moodle on each request. The current suite result is **302 passed, 1 xfailed**. This includes `test_moodle_can_switch_provider_and_model_between_requests`, which switches from Ollama `qwen2.5:7b-instruct` to Gemini `gemini-4-argon` through `/admin/config` and `/chat`. Rows below that mention `native` or `LLM_BACKEND` describe the first pass.

**Verdict: PASS.** Spec step 10 (switching the default backend) is deferred; see below.
**Date:** 2026-11-16 · **Fix cycles:** 1 (in-loop: event-loop reuse for the sync structured path)

## Test results
- `pytest -q`: **310 passed, 1 xfailed.** The xfail is the pre-existing ERR-001. Before this track the result was 254 passed, 1 xfailed.
- With `LLM_BACKEND=langchain` set in the shell environment: 310 passed, 1 xfailed. `conftest.py` now pins `LLM_BACKEND` and the tracing env vars, so the developer's `.env` can't leak into tests.
- There are 56 new tests in `tests/test_llm_provider.py`, all offline.

## Manual smoke tests (local Ollama, `qwen2.5:7b-instruct`)
| Check | native | langchain |
|---|---|---|
| `generate_messages` text | ✅ | ✅ |
| `generate_messages` JSON mode | ✅ | ✅ |
| `generate_answer_async` with the real prompt bundle | ✅ | ✅ |
| `generate_structured` (Pydantic schema) | n/a | ✅ |
| Structured suggestions, 2 consecutive sync calls (loop reuse) | n/a | ✅ LLM output, not the fallback |
| Unknown model → `ollama returned HTTP 404: model '…' not found` | n/a | ✅ |

OpenAI and Gemini were **not** smoke-tested against the real APIs. That would send data to external paid services, and the spec requires the developer's sign-off for it.

## Acceptance criteria
| # | Criterion | Result |
|---|---|---|
| 1 | `api/chat.py` and `suggestion_generator.py` are unchanged except for opt-in structured suggestions; `ChatRequest`/`ChatResponse` are unchanged | ✅ This track made no edits to `chat.py` or `schemas.py` (the 1-line diff in `chat.py` predates this track). `suggestion_generator` changes only under `llm_backend == "langchain"`. |
| 2 | `LLM_BACKEND=native` behaves the same as before | ✅ All existing tests pass unchanged. The native request builders are shared and produce the same payloads; tests compare them against the LangChain payloads. |
| 3 | `LLM_BACKEND=langchain` works with all 3 providers; parity tests cover timeout, retries=0, temperature and token limit | ✅ Covered by mocked tests for all three providers and the real Ollama smoke test. OpenAI and Gemini are not smoke-tested yet. |
| 4 | Runtime provider, model and key changes apply on the next request under both backends | ✅ `test_runtime_key_change_applies_to_next_model`. Models are built per call from `get_settings()`. |
| 5 | No hardcoded model, provider or key | ✅ Grep in `app/` found no model names or keys. Provider names appear only as the supported-provider list. |
| 6 | No LangSmith calls by default | ✅ `apply_tracing_policy()` runs at the top of `main.py` and when `llm_provider` is imported. Tests assert both env vars are `"false"`. |
| 7 | `generate_structured` returns validated objects (3 providers, mocked) and raises `ProviderError` on malformed output | ✅ Primary path, JSON-mode fallback, malformed output (3 cases), auth error with no fallback, timeout. |
| 8 | Dead modules and the sync `generate_answer` are gone; the HTTP status is reported | ✅ Deleted after grep confirmed no importers. `test_native_http_error_reports_real_status[400/404/500]`. |
| 9 | Existing comments are preserved | ✅ The OpenAI temperature comment, the cancellation log line, and the config and suggestion comments are kept. |

## Findings fixed during evaluation
1. **Sync structured calls used `asyncio.run` once per request.** langchain-openai `lru_cache`s its async httpx client per process, so later calls would reuse connections bound to a closed loop ("Event loop is closed"). I added `generate_structured_sync`, which runs on one long-lived bridge loop, plus a test that asserts loop reuse.
2. **LangChain deprecation warning.** In langchain-core 1.x, `message.text` is a callable `str` subclass, so `_message_text` now checks `isinstance(str)` first.
3. **Env leakage into tests.** `conftest.py` now pins `LLM_BACKEND=native` and the tracing variables.

## Remaining / follow-ups
- **Spec step 10:** the default stays `native`. Switch it to `langchain` after smoke tests against real OpenAI and Gemini keys (see DECISION-004).
- Remove the native path one release after the switch.
- `ChatGoogleGenerativeAI` does not use `gemini_base_url`. The native path didn't either, so this keeps parity.
