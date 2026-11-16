# Track Spec: LangChain Foundation & Provider Integration

## Objectives
- Move chat generation for OpenAI, Gemini and Ollama onto LangChain chat models, **behind `app/services/llm_provider.py`**. That module stays the single provider abstraction. Callers (`api/chat.py`, `suggestion_generator.py`) don't change.
- Add a typed structured-output function that the LangGraph nodes (track 2) and validator (track 3) will use.
- Keep provider, model and credential configuration exactly as it is today: Moodle supplies the provider and model per request, `get_settings()` supplies keys and limits, and nothing is hardcoded.
- Absorb `provider-consolidation_20261116`: remove dead modules and repeated provider branches, and fix the error-status bug.

## Non-goals
- Embeddings stay on `embedding_provider.py`. The vectors and Chroma collection names must not change.
- The vector store, parser, chunker and indexing don't change, and there is no `langchain-chroma` or LangChain loaders.
- Prompt files and `prompt_builder._fill` stay as they are (no `ChatPromptTemplate` migration).
- No LangGraph in this track.

## Implementation Steps
1. **Dependencies.** Declare `langchain-core`, `langchain-openai`, `langchain-google-genai`, `langchain-ollama` and `langgraph` (for track 2) in `requirements.txt` with compatible ranges. Base the ranges on the installed `.venv` versions: core 1.7.x, openai 1.1.x, google-genai 4.3.x, ollama 1.1.x, langgraph 1.2.x. `app/` must import only `langchain_core` and the provider packages, never the `langchain` umbrella package. Coordinate with `dependency-hygiene_20261116`.
2. **Disable tracing by default.** Add a setting `langsmith_tracing: bool = False`. When it is false, force `LANGSMITH_TRACING=false` and `LANGCHAIN_TRACING_V2=false` in the process environment at startup, so student questions and course content are never sent to LangSmith by accident. Document this in `.env.example`.
3. **Model factory.** Add a private `_chat_model(provider, model, *, json_mode=False)` in `llm_provider.py`. It builds a new model on **every call** from `get_settings()`, so runtime key and model changes take effect immediately. Never use a module-level singleton, and never log keys.
   - **OpenAI:** `ChatOpenAI(model, api_key=openai_api_key, base_url=openai_base_url, timeout=openai_timeout_seconds, max_retries=0)`. Set `max_completion_tokens` only when it is greater than 0. Do **not** set a temperature (the installed default is `None`), which keeps compatibility with reasoning models.
   - **Gemini:** `ChatGoogleGenerativeAI(model, google_api_key=gemini_api_key, temperature=gemini_temperature if >= 0 else None, max_output_tokens=gemini_max_output_tokens or None, timeout=gemini_timeout_seconds, max_retries=0)`. Both must be **explicit**, because the library defaults are 0.7 and 6 retries.
   - **Ollama:** `ChatOllama(model, base_url=ollama_base_url, client_kwargs={"timeout": ollama_timeout_seconds})`. Use `format="json"` when `json_mode`.
   - Keep the existing checks: unsupported provider, empty model, and missing key (`"OPENAI_API_KEY is not configured."`, etc.) all raise `ProviderError` before any network call.
4. **Backend switch for gradual rollout.** Add a setting `llm_backend: Literal["native", "langchain"] = "native"`. The existing public functions dispatch on it:
   - `generate_answer_async(route, context, history, provider, model)`: same signature, uses `await model.ainvoke(messages)`.
   - `generate_messages(messages, provider, model, json_mode)`: same signature, uses `model.invoke`.
   - Message conversion goes from the `{"role","content"}` dicts produced by `build_prompt_bundle` to `SystemMessage`/`HumanMessage`/`AIMessage`.
5. **Structured output.** Add a new public function, `async def generate_structured(messages, schema: type[BaseModel], provider, model, *, timeout=None) -> BaseModel`. It always uses LangChain and is independent of `llm_backend`.
   - Primary path: `with_structured_output(schema)`.
   - Fallback: if the model can't do that, use JSON mode plus `schema.model_validate_json`.
   - Any failure raises `ProviderError`. This is the only structured-output API the later tracks use.
6. **Error parity.**
   - Wrap LangChain and provider SDK exceptions in `ProviderError`, including `HTTP <status>: <body[:1000]>` when available.
   - Re-raise `asyncio.CancelledError` unchanged.
   - Treat empty content as `"<provider> returned an empty answer."`.
7. **Cleanup** (formerly provider-consolidation):
   - Delete `services/openai_client.py` and `services/gemini_client.py` after confirming with grep that nothing imports them.
   - Delete the sync `generate_answer`, which has no callers.
   - Fix `exc.response.status_code if exc.response else 'unknown'` to use `is not None`. A `requests.Response` is falsy for 4xx/5xx, so the current code always reports "unknown".
   - Factor out the remaining native-path duplication.
8. **Suggestion generator** (first real consumer of structured output): when `llm_backend == "langchain"`, use `generate_structured` with a `Suggestions(BaseModel)` schema. Keep `_parse_suggestions` and `_fallback_suggestions` as fallbacks.
9. **Parity tests**, using the track-1 test harness and LangChain fake models or mocked HTTP:
   - For each provider, check that the request carries the same model, base URL, token limit and temperature rules on both backends.
   - Check key rotation: a changed runtime config produces a new key on the next call.
   - Check error mapping (502 path) and cancellation propagation.
10. **Flip the default** to `llm_backend="langchain"` only after the tests pass and a manual smoke test against each available provider. Record this in decision-log.md. The native path stays for one release as a rollback, and its removal is a follow-up.

## Acceptance Criteria
- [ ] `api/chat.py` and `suggestion_generator.py` are unchanged except for opt-in structured suggestions. `ChatRequest` and `ChatResponse` are unchanged.
- [ ] With `LLM_BACKEND=native`, behaviour and tests are the same as before this track.
- [ ] With `LLM_BACKEND=langchain`, all three providers generate correctly, and parity tests prove the timeout, retry count (0), temperature and token-limit settings.
- [ ] Changing the provider, model or key via `POST /admin/config` takes effect on the next request without a restart, under both backends.
- [ ] No model name, provider or key is hardcoded (enforce by grep in review).
- [ ] With default settings, no LangSmith network calls are made (test that the tracing env vars are `"false"`).
- [ ] `generate_structured` returns a validated Pydantic object for all three providers (mocked), and raises `ProviderError` on malformed output.
- [ ] `openai_client.py`, `gemini_client.py` and the sync `generate_answer` are gone. The HTTP error status is reported correctly.
- [ ] Existing code comments are preserved in the files that are kept.

## Risks / Notes
- Ollama structured output depends on the model. The fallback in step 5 handles models without tool calling.
- `openai_temperature` exists in Settings but isn't used today. Keep it unused (parity) and leave a comment.
- Re-check the LangChain parameter names against the installed versions during implementation. The names above were verified against site-packages on 2026-11-16.

## Dependencies
- test-harness_20261116 (parity tests)
- dependency-hygiene_20261116 (requirements split; coordinate the declarations in step 1)
- Supersedes provider-consolidation_20261116
