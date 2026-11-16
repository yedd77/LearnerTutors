# Track Spec: Provider Code Consolidation

> **SUPERSEDED (2026-11-16)** by `langchain-foundation_20261116`, which carries out all of the requirements below (dead-module removal, deduplication and the `exc.response` fix) while moving `llm_provider.py` onto LangChain. See DECISION-001.

## Goal
One clear implementation per provider for chat generation, with dead modules removed, and with no change to external behaviour.

## Requirements
- Delete `app/services/openai_client.py` and `app/services/gemini_client.py`. Before deleting, confirm with grep that nothing imports them.
- In `app/services/llm_provider.py`:
  - Factor out provider and model resolution and validation, OpenAI/Ollama payload construction, the Gemini message conversion (`system_instruction` + `contents`), and error wrapping.
  - These are currently repeated across `generate_answer`, `generate_messages` and `generate_answer_async`.
- Remove the sync `generate_answer` if nothing calls it (verify; `chat.py` uses the async version). Otherwise, make it a thin wrapper.
- Keep these behaviours:
  - `json_mode` (OpenAI `response_format`, Ollama `format`, Gemini `response_mime_type`)
  - `max_completion_tokens` and `max_output_tokens` handling
  - temperature is omitted for OpenAI
  - `asyncio.CancelledError` propagation
  - `ProviderError` messages that keep 1000 characters of the body
- Fix the latent bug `exc.response.status_code if exc.response else 'unknown'`: `requests.Response.__bool__` is False for 4xx/5xx responses, so this currently always reports "unknown". Use `is not None`.

## Acceptance Criteria
- The track 1 test suite passes, plus new unit tests for each provider branch (mocked HTTP and genai).
- `grep -r "openai_client\|gemini_client" app eval` returns nothing.
- `llm_provider.py` is shorter, and each provider's request shape is defined in exactly one place.

## Out of Scope
- Streaming responses, new providers, and changes to the embedding or illustration providers (they may reuse the helpers, but that is not required).

## Technical Notes
- `suggestion_generator.py` uses `generate_messages(..., json_mode=True)`. Keep that signature.
- The Gemini async client needs `client.aio.aclose()` in `finally`.

## Dependencies
- test-harness_20261116
