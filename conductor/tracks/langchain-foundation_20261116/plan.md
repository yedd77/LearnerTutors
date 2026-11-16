# Plan: LangChain Foundation & Provider Integration

Spec: `spec.md`. `app/services/llm_provider.py` stays the only provider abstraction. `api/chat.py` is not changed. `suggestion_generator.py` only gains the opt-in structured path. All tests are offline: LangChain models are either inspected (request payload and params) or replaced with fakes. No network calls.

Parameter names were verified against `.venv` site-packages on 2026-11-16: langchain-core 1.7.4, langchain-openai 1.1.9, langchain-google-genai 4.3.7, langchain-ollama 1.1.0, langgraph 1.2.19.
- `ChatOpenAI`: `max_completion_tokens` is an alias of `max_tokens`, and `temperature` defaults to `None`.
- `ChatGoogleGenerativeAI`: `temperature` defaults to 0.7 and `max_retries` to 6, so both are set explicitly.
- `ChatOllama`: `client_kwargs` is passed to both the sync and async httpx clients.

## DAG

```
T1 deps ─┐
T2 settings + tracing ─┬─► T3 model factory + messages ─► T4 backend dispatch ─┬─► T6 cleanup ──────┐
                       │                                 T5 generate_structured ┴─► T7 suggestions ──┼─► T9 verify
                       └──────────────────────────────────────────────────────► T8 parity tests ───┘
```

T1 and T2 are independent. T4 and T5 both need T3. T8 is written alongside T3–T7.

## Tasks

- [x] **T1** Add `langchain-core`, `langchain-openai`, `langchain-google-genai`, `langchain-ollama` and `langgraph` to `requirements.txt`, with ranges compatible with the installed versions. `app/` never imports the `langchain` umbrella package.
- [x] **T2** In `config.py`:
  - Add `llm_backend: Literal["native","langchain"] = "native"` and `langsmith_tracing: bool = False`.
  - Add `apply_tracing_policy()`. When tracing is off, it forces `LANGSMITH_TRACING` and `LANGCHAIN_TRACING_V2` to `"false"`.
  - Call it at the top of `app/main.py`, before any LangChain import. langsmith caches env lookups, so this must run early.
  - Document both settings in `.env.example`.
- [x] **T3** In `llm_provider.py`:
  - Add `_resolve(provider, model)`, which holds the shared provider/model/key validation.
  - Add `_chat_model(provider, model, *, json_mode=False)`. It builds a new model per call from `get_settings()`, with `max_retries=0`, and never logs keys.
  - Add `_to_lc_messages()` for the role dict → `SystemMessage`/`HumanMessage`/`AIMessage` conversion.
  - Add `_provider_error()`, which maps exceptions to `ProviderError` with `HTTP <status>: <body[:1000]>` when the status is known.
- [x] **T4** `generate_answer_async` and `generate_messages` dispatch on `llm_backend`. Their signatures don't change. The native code paths stay byte-for-byte equivalent in behaviour.
- [x] **T5** `generate_structured(messages, schema, provider, model, *, timeout=None)`:
  - Primary path: `with_structured_output(schema)`.
  - Fallback: JSON mode plus `schema.model_validate_json`.
  - Every failure raises `ProviderError`. `CancelledError` passes through. `timeout` uses `asyncio.wait_for`.
- [x] **T6** Cleanup:
  - Grep-confirm, then delete `openai_client.py`, `gemini_client.py` and the sync `generate_answer`.
  - Fix the `exc.response is not None` status bug.
  - Factor the duplicated native branches into shared helpers. Keep the existing comments.
- [x] **T7** `suggestion_generator.generate_document_suggestions`: when `llm_backend == "langchain"`, call `generate_structured` with a `Suggestions` schema, then validate the result with the existing `_parse_suggestions` rules. Any failure falls back to the existing `_fallback_suggestions`.
- [x] **T8** `tests/test_llm_provider.py`:
  - Per-provider factory params: model, base URL, token limit, temperature rule, timeout, retries=0.
  - Key rotation through the runtime config.
  - Validation errors are raised before any model is built.
  - Native error status fix (HTTP 4xx reported).
  - LangChain error mapping and the chat 502 path.
  - Cancellation propagation.
  - Message conversion.
  - `generate_structured`: success, fallback, and malformed output.
  - Tracing env defaults.
  - Structured suggestions and their fallback.
- [x] **T9** Verify:
  - The full suite is green on both backends (`LLM_BACKEND` defaults to native; the parity tests cover langchain).
  - Grep for hardcoded models and keys, and for any `import langchain` umbrella import.
  - The default stays `native` until a real-provider smoke test is run (spec step 10). Record this in the decision log.
