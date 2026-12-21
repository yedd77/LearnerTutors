"""Live checks behind ``POST /admin/test-configuration``.

Each check makes one small real request with the configuration Moodle sent,
including unsaved values, and reports ``pass``, ``fail`` or ``skipped``. The
checks run concurrently and each catches its own errors, so one failing
provider never stops the others. Nothing is persisted.

Client messages are fixed, safe wording chosen from the HTTP status or error
type; provider error text is only logged server-side, with any supplied keys
redacted.
"""
import asyncio
import logging
from typing import Literal, TypedDict

import requests
from pydantic import BaseModel, ValidationError

from app.config import EMBEDDING_PROVIDERS, Settings
from app.ingestion.image_descriptions import parse_json
from app.providers import embedding_provider, llm_provider
from app.tools import illustrations
from app.providers.embedding_provider import EmbeddingError
from app.providers.llm_provider import SUPPORTED_PROVIDERS, ProviderError

logger = logging.getLogger(__name__)

# Upper bounds per check. Image generation is slower than a one-word chat reply.
# The checks run concurrently and Moodle waits for the whole response, so every
# limit must stay below the plugin's HTTP timeout (observed: a 58 s test reached
# Moodle, 120 s tests did not). A slower image then reports "did not respond in
# time" instead of the whole test failing in Moodle.
LLM_CHECK_TIMEOUT_SECONDS = 60.0
IMAGE_CHECK_TIMEOUT_SECONDS = 45.0
EMBEDDING_CHECK_TIMEOUT_SECONDS = 60.0
EMBEDDING_CHECK_TEXT = "configuration test"
VISION_CHECK_PROMPT = ('Describe this image in five words. Reply with only a JSON object: '
                       '{"description": "<five words>"}')

_PROVIDER_LABELS = {"openai": "OpenAI", "gemini": "Gemini", "ollama": "Ollama"}

# DEBUG ONLY: when True, the Ollama fallback checks send no request and report "pass".
# The fallback model is NOT tested while this is on. Set back to False before release.
DEBUG_SKIP_FALLBACK_CHECKS = False
_DEBUG_FALLBACK_MESSAGE = "Debug: fallback model check disabled; not tested."


class CheckResult(TypedDict):
    """Outcome of one check, as returned to Moodle."""
    status: Literal["pass", "fail", "skipped"]
    message: str


class _StructuredCheck(BaseModel):
    """Tiny schema for the structured-output checks; only its shape is validated."""
    word: str
    number: int


class _VisionCheck(BaseModel):
    """Tiny schema for the vision JSON check; only its shape is validated."""
    description: str


def _result(status: Literal["pass", "fail", "skipped"], message: str) -> CheckResult:
    return {"status": status, "message": message}


def _redact(text: str, settings: Settings) -> str:
    """Remove every configured provider key from ``text`` before it is logged."""
    for secret in (settings.openai_api_key, settings.gemini_api_key,
                   settings.image_openai_api_key, settings.image_gemini_api_key,
                   settings.embedding_openai_api_key, settings.embedding_gemini_api_key,
                   settings.vision_openai_api_key, settings.vision_gemini_api_key):
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def _failure_message(exc: BaseException, label: str) -> str:
    """Safe client wording for a provider failure; never includes provider error text."""
    if isinstance(exc, TimeoutError):
        return f"{label} did not respond in time."
    status, _ = llm_provider._http_details(exc)
    if status in (401, 403):
        return f"{label} rejected the API key (HTTP {status})."
    if status == 404:
        return f"{label}: the model was not found or is not available (HTTP 404). Check the model name."
    if status == 429:
        return f"{label} is rate-limited or out of quota (HTTP 429)."
    if status is not None and status >= 500:
        return f"{label} provider is temporarily unavailable (HTTP {status})."
    if status is not None:
        return f"{label} rejected the request (HTTP {status}). Check the model name."
    if llm_provider._is_connection_failure(exc):
        return f"{label} could not be reached."
    return f"{label} test failed. See the backend log for details."


def _log_failure(check: str, exc: BaseException, settings: Settings) -> None:
    detail = _redact(f"{type(exc).__name__}: {exc}", settings)[:500]
    logger.warning("config_check.fail check=%s error=%s", check, detail)


def _missing_key_message(provider: str, settings: Settings) -> str | None:
    """Return a failure message if ``provider`` needs a chat key that is not configured."""
    if provider == "openai" and not settings.openai_api_key:
        return "No OpenAI API key is configured."
    if provider == "gemini" and not settings.gemini_api_key:
        return "No Gemini API key is configured."
    return None


async def _check_generation(check: str, provider: str, model: str, settings: Settings,
                            label: str, success: str, *, structured: bool = False) -> CheckResult:
    """Validate the selection, then send one tiny prompt within the check timeout.

    ``structured`` asks for a ``_StructuredCheck`` object through the same path as
    ``generate_structured`` (native structured output, then JSON mode), which the
    classifier, RAG graph nodes and the exam/quiz/flashcards/notes tools rely on.
    """
    if provider not in SUPPORTED_PROVIDERS:
        return _result("fail", f"Unsupported chat provider: {provider}.")
    if not model:
        return _result("fail", "No model is selected.")
    missing = _missing_key_message(provider, settings)
    if missing:
        return _result("fail", missing)
    if structured:
        call = llm_provider.check_structured(provider, model, settings, _StructuredCheck)
        empty = llm_provider._STRUCTURED.empty
    else:
        call = llm_provider.check_generation(provider, model, settings)
        empty = llm_provider._GENERATION.empty
    try:
        await asyncio.wait_for(call, LLM_CHECK_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # ProviderError, TimeoutError or anything unexpected
        _log_failure(check, exc, settings)
        if isinstance(exc, ProviderError) and str(exc).endswith(empty):
            return _result("fail", f"{label} returned an empty response.")
        if isinstance(exc, ProviderError) and "malformed structured output" in str(exc):
            return _result("fail", f"{label} did not return valid structured output (JSON).")
        return _result("fail", _failure_message(exc, label))
    return _result("pass", success)


async def check_llm(settings: Settings) -> CheckResult:
    """Main chat model: the selected provider and model."""
    provider = (settings.llm_provider or "").lower()
    label = f"Main LLM ({_PROVIDER_LABELS.get(provider, provider)})"
    return await _check_generation("llm", provider, settings.llm_model.strip(), settings,
                                   label, "Main LLM is responding.")


async def check_llm_structured(settings: Settings) -> CheckResult:
    """Main chat model: structured output (classification, graph nodes, generation tools)."""
    provider = (settings.llm_provider or "").lower()
    label = f"Main LLM structured output ({_PROVIDER_LABELS.get(provider, provider)})"
    return await _check_generation("llm_structured", provider, settings.llm_model.strip(),
                                   settings, label, "Main LLM returned valid structured output.",
                                   structured=True)


async def check_fallback_model(settings: Settings, fallback_model: str) -> CheckResult:
    """Local fallback: always Ollama, with the administrator's fallback model."""
    if not fallback_model:
        return _result("skipped", "No fallback model is configured.")
    if DEBUG_SKIP_FALLBACK_CHECKS:
        return _result("pass", _DEBUG_FALLBACK_MESSAGE)
    return await _check_generation("fallback_model", "ollama", fallback_model, settings,
                                   "Ollama fallback model", "Ollama fallback model is responding.")


async def check_fallback_structured(settings: Settings, fallback_model: str) -> CheckResult:
    """Local fallback: structured output, since generate_structured can fall back to it."""
    if not fallback_model:
        return _result("skipped", "No fallback model is configured.")
    if DEBUG_SKIP_FALLBACK_CHECKS:
        return _result("pass", _DEBUG_FALLBACK_MESSAGE)
    return await _check_generation("fallback_structured", "ollama", fallback_model, settings,
                                   "Ollama fallback model structured output",
                                   "Ollama fallback model returned valid structured output.",
                                   structured=True)


async def check_image_generation(settings: Settings) -> CheckResult:
    """Image provider: generate one small image and discard it."""
    if not settings.image_model.strip():
        return _result("skipped", "No image generation model is configured.")
    provider = (settings.image_provider or "openai").lower()
    label = f"Image generation ({_PROVIDER_LABELS.get(provider, provider)})"
    try:
        # Validation only (provider, key, reuse rule); these messages contain no secrets.
        illustrations._selected_image_key(settings)
    except RuntimeError as exc:
        return _result("fail", str(exc))
    try:
        # The thread cannot be cancelled; on timeout it finishes in the background.
        await asyncio.wait_for(asyncio.to_thread(illustrations.check_image_generation, settings),
                               IMAGE_CHECK_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_failure("image_generation", exc, settings)
        return _result("fail", _failure_message(exc, label))
    return _result("pass", "Image generation is working.")


async def check_embedding(settings: Settings, requested: bool) -> CheckResult:
    """Embedding provider: embed one short text and expect one non-empty vector.

    Runs only when Moodle asks (``test_embedding``): a blank model is a valid
    selection (the provider default), so it cannot signal "skip".
    """
    if not requested:
        return _result("skipped", "Embedding check not requested.")
    provider = (settings.embedding_provider or "").lower()
    model = settings.resolved_embedding_model
    label = f"Embedding ({_PROVIDER_LABELS.get(provider, provider)})"
    if provider not in EMBEDDING_PROVIDERS:
        return _result("fail", f"Unsupported embedding provider: {provider}.")
    if not model:
        return _result("fail", "No embedding model is selected.")
    reuse = settings.embedding_reuse_chat_api_key
    if reuse:
        reuse_error = embedding_provider.chat_key_reuse_error(provider, settings.llm_provider)
        if reuse_error:
            return _result("fail", reuse_error)
    if provider != "ollama" and not embedding_provider.embedding_api_key(provider, settings):
        if reuse:
            return _result("fail", f"No {_PROVIDER_LABELS[provider]} chat API key is configured "
                                   "to reuse for embeddings.")
        return _result("fail", f"No {_PROVIDER_LABELS[provider]} API key is configured for embeddings.")
    try:
        # The thread cannot be cancelled; on timeout it finishes in the background.
        vectors = await asyncio.wait_for(
            asyncio.to_thread(embedding_provider.embed_texts, [EMBEDDING_CHECK_TEXT],
                              "RETRIEVAL_QUERY", settings),
            EMBEDDING_CHECK_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_failure("embedding", exc, settings)
        cause = exc.__cause__
        if isinstance(exc, EmbeddingError) and cause is None:
            # Raised by our own validation (e.g. wrong vector count): no provider text.
            return _result("fail", f"{label}: {exc}")
        if isinstance(cause, (requests.ConnectionError, requests.Timeout)):
            return _result("fail", f"{label} could not be reached.")
        return _result("fail", _failure_message(exc, label))
    if len(vectors) != 1 or not vectors[0]:
        return _result("fail", f"{label} returned no usable vector.")
    return _result("pass", f"{provider} {model} returned a {len(vectors[0])}-dimension vector.")


def _vision_check_image() -> bytes:
    """A small PNG (a red square on white) for the vision check."""
    from io import BytesIO

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).rectangle((32, 32, 96, 96), fill="red")
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


async def check_vision(settings: Settings) -> CheckResult:
    """Vision model: describe one small image as JSON, as document image analysis does.

    Indexing calls ``describe_image`` with ``json_mode=True`` and validates the
    reply, so a model that only answers in prose fails here rather than at indexing.
    """
    provider = (settings.vision_provider or "").lower()
    model = settings.vision_model.strip()
    if not provider or not model:
        return _result("skipped", "No vision model is configured.")
    label = f"Vision ({_PROVIDER_LABELS.get(provider, provider)})"
    if provider not in SUPPORTED_PROVIDERS:
        return _result("fail", f"Unsupported vision provider: {provider}.")
    if provider in ("openai", "gemini") and not llm_provider.vision_api_key(provider, settings):
        return _result("fail", f"No {_PROVIDER_LABELS.get(provider, provider)} API key is configured "
                               "for the vision model.")
    try:
        # The thread cannot be cancelled; on timeout it finishes in the background.
        text = await asyncio.wait_for(
            # The test image is drawn in the thread too (importing PIL blocks).
            asyncio.to_thread(lambda: llm_provider.describe_image(
                _vision_check_image(), VISION_CHECK_PROMPT,
                provider, model, settings, json_mode=True)),
            LLM_CHECK_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_failure("vision", exc, settings)
        if isinstance(exc, ProviderError) and str(exc).endswith(llm_provider._GENERATION.empty):
            return _result("fail", f"{label} returned an empty response.")
        return _result("fail", _failure_message(exc, label))
    try:
        parse_json(text, _VisionCheck)
    except (ValueError, ValidationError) as exc:
        _log_failure("vision", exc, settings)
        return _result("fail", f"{label} did not return valid JSON for an image.")
    return _result("pass", "Vision model described a test image as JSON.")


async def run_configuration_checks(settings: Settings, fallback_model: str,
                                   test_embedding: bool = False) -> dict[str, CheckResult]:
    """Run the provider checks concurrently and return a result per check.

    An unexpected error in one check becomes that check's ``fail`` result.
    """
    names = ("llm", "llm_structured", "fallback_model", "fallback_structured",
             "image_generation", "embedding", "vision")
    outcomes = await asyncio.gather(
        check_llm(settings),
        check_llm_structured(settings),
        check_fallback_model(settings, fallback_model),
        check_fallback_structured(settings, fallback_model),
        check_image_generation(settings),
        check_embedding(settings, test_embedding),
        check_vision(settings),
        return_exceptions=True,
    )
    results: dict[str, CheckResult] = {}
    for name, outcome in zip(names, outcomes):
        if isinstance(outcome, asyncio.CancelledError):
            raise outcome
        if isinstance(outcome, BaseException):
            _log_failure(name, outcome, settings)
            outcome = _result("fail", "The test could not be completed. See the backend log.")
        results[name] = outcome
    return results
