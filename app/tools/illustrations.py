"""/explain illustrations: generate an image, store it, serve it via a signed URL."""
import asyncio
import base64
import hashlib
import hmac
import time
import uuid
import logging
from pathlib import Path
from typing import Any

import requests
from fastapi.responses import FileResponse

from app.common import errors
from app.common.errors import AppError
from app.config import get_settings
from app.providers import api_usage

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "storage" / "illustrations"

logger = logging.getLogger(__name__)

def image_ttl_seconds() -> int:
    """How long an illustration lives, in seconds (at leasts 1 minutes)."""
    return max(1,int(get_settings().illustration_ttl_minutes))*60


def _signature(image_id: str, expires: int) -> str:
    """HMAC-SHA256 of ``image_id:expires``, keyed with RAG_API_KEY."""
    secret = get_settings().rag_api_key
    if not secret:
        raise RuntimeError("RAG_API_KEY is not configured.")
    message = f"{image_id}:{expires}".encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def _build_prompt(question: str, answer: str, context: str) -> str:
    """Image prompt: infographic instructions plus truncated question, answer and course text."""
    return (
        "Create an accurate educational infographic for a university student. "
        "Use a clear visual hierarchy, diagrams, arrows, stages and concise labels. "
        "Avoid paragraphs, tiny text, logos, watermarks and unsupported facts. "
        "Use the supplied course material as the factual source.\n\n"
        f"Question: {question[:2000]}\n\n"
        f"Explanation: {answer[:5000]}\n\n"
        f"Course material: {context[:9000]}"
    )


class IllustrationError(RuntimeError):
    """Image generation failed. ``app_code`` is A03 + cause (see app/common/errors.py), e.g. A0303."""

    def __init__(self, message: str, cause: str = "99"):
        super().__init__(message)
        self.app_code = errors.provider_code("03", cause)


def _request_cause(exc: BaseException) -> str:
    """Cause for a failed image request: 05 for timeouts/connection errors, 07 for a bad response."""
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return "05"
    return "99" if isinstance(exc, requests.RequestException) else "07"


def _selected_image_key(settings: Any) -> str:
    """Return the API key for the image provider: the image key, or the chat key if reuse is on."""
    provider = (settings.image_provider or "openai").lower()
    if provider not in {"openai", "gemini"}:
        raise IllustrationError(f"Unsupported image generation provider: {provider}", "08")

    if settings.reuse_chat_api_key:
        if settings.llm_provider != provider:
            raise IllustrationError(
                "The chat API key can only be reused when chat and image providers match.", "10"
            )
        key = settings.openai_api_key if provider == "openai" else settings.gemini_api_key
    else:
        key = (
            settings.image_openai_api_key
            if provider == "openai"
            else settings.image_gemini_api_key
        )

    if not key:
        credential_name = "OPENAI" if provider == "openai" else "GEMINI"
        raise IllustrationError(
            f"No {credential_name} image API key is configured. Enter an image-provider key "
            "or enable reuse of the matching chat-provider key.", "10"
        )
    return key


def _generate_openai_image(prompt: str, settings: Any, api_key: str,
                           quality: str = "medium") -> bytes:
    """Generate a 1024x1024 PNG with the OpenAI images API and return its bytes."""
    if not settings.image_model:
        raise IllustrationError("Image generation model is not configured in Moodle settings.", "09")
    try:
        response = requests.post(
            f"{settings.openai_base_url.rstrip('/')}/images/generations",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": settings.image_model,
                "prompt": prompt,
                "size": "1024x1024",
                "quality": quality,
                "output_format": "png",
                "n": 1,
            },
            timeout=max(settings.openai_timeout_seconds, 180),
        )
    except BaseException:
        api_usage.record_request("openai", settings.image_model, ok=False, operation_name="image_generation")
        raise
    api_usage.record_request("openai", settings.image_model, ok=getattr(response, "status_code", 200) < 400,
                           operation_name="image_generation")
    try:
        response.raise_for_status()
        encoded = response.json()["data"][0]["b64_json"]
        return base64.b64decode(encoded, validate=True)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = exc.response.text[:800] if exc.response is not None else str(exc)
        raise IllustrationError(f"OpenAI image generation returned HTTP {status}: {detail}",
                                errors.cause_for_status(status if isinstance(status, int) else None)) from exc
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        raise IllustrationError(f"OpenAI image generation failed: {exc}", _request_cause(exc)) from exc


def _generate_gemini_image(prompt: str, settings: Any, api_key: str) -> bytes:
    """Generate an image with a Gemini image-capable model and return the first image's bytes."""
    if not settings.image_model:
        raise IllustrationError("Image generation model is not configured in Moodle settings.", "09")
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        with api_usage.operation("image_generation"):
            response = api_usage.counted("gemini", settings.image_model, lambda: client.models.generate_content(
                model=settings.image_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            ), usage=lambda _: None)
        for candidate in response.candidates or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", []) or []:
                inline_data = getattr(part, "inline_data", None)
                image_data = getattr(inline_data, "data", None)
                if isinstance(image_data, bytes) and image_data:
                    return image_data
                if isinstance(image_data, str) and image_data:
                    return base64.b64decode(image_data, validate=True)
        raise IllustrationError("Gemini returned no image data. Check that the selected model supports "
                                "image output.", "06")
    except RuntimeError:
        raise
    except Exception as exc:
        status = getattr(exc, "code", None)
        cause = errors.cause_for_status(status) if isinstance(status, int) else "99"
        raise IllustrationError(f"Gemini image generation failed: {type(exc).__name__}: {exc}", cause) from exc


def _generate_image_bytes(question: str, answer: str, context: str) -> bytes:
    """Generate the illustration with the image provider and model selected in Moodle."""
    settings = get_settings()
    provider = (settings.image_provider or "openai").lower()
    api_key = _selected_image_key(settings)
    prompt = _build_prompt(question, answer, context)

    if provider == "openai":
        return _generate_openai_image(prompt, settings, api_key)
    if provider == "gemini":
        return _generate_gemini_image(prompt, settings, api_key)
    raise IllustrationError(f"Unsupported image generation provider: {provider}", "08")


def check_image_generation(settings: Any) -> int:
    """Generate one small test image with ``settings`` and return its size in bytes.

    Used by the admin configuration test, so ``settings`` may hold unsaved keys.
    The image is discarded: nothing is stored and no URL is created. OpenAI is
    asked for low quality to keep the test cheap. Raises RuntimeError on failure.
    """
    provider = (settings.image_provider or "openai").lower()
    api_key = _selected_image_key(settings)
    prompt = "A simple flat icon of an open book on a plain white background. No text."
    if provider == "openai":
        image_bytes = _generate_openai_image(prompt, settings, api_key, quality="low")
    elif provider == "gemini":
        image_bytes = _generate_gemini_image(prompt, settings, api_key)
    else:
        raise IllustrationError(f"Unsupported image generation provider: {provider}", "08")
    if not image_bytes:
        raise IllustrationError("Image provider returned an empty image.", "06")
    return len(image_bytes)


def _store_image(image_bytes: bytes) -> str:
    """Save the PNG under a random ID and return a signed URL valid for IMAGE_TTL seconds."""
    if not image_bytes:
        raise IllustrationError("Image provider returned an empty image.", "06")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    image_id = uuid.uuid4().hex
    (IMAGE_DIR / f"{image_id}.png").write_bytes(image_bytes)
    expires = int(time.time()) + image_ttl_seconds()
    signature = _signature(image_id, expires)
    return f"/api/v1/illustrations/{image_id}?expires={expires}&signature={signature}"


def generate_illustration(question: str, answer: str, context: str) -> str:
    """Generate and store an illustration synchronously; return its signed URL."""
    return _store_image(_generate_image_bytes(question, answer, context))


def serve_illustration(image_id: str, expires: int, signature: str) -> FileResponse:
    """Return the stored PNG if the signed URL is valid (404 unknown ID, 403 bad or expired link)."""
    if len(image_id) != 32 or any(c not in "0123456789abcdef" for c in image_id):
        raise AppError("B0703", "Illustration not found.")
    now = int(time.time())
    if expires < now or expires > now + image_ttl_seconds() + 60:
        raise AppError("B0004", "Illustration link expired.")
    expected = _signature(image_id, expires)
    if not hmac.compare_digest(signature, expected):
        raise AppError("B0003", "Invalid illustration signature.")
    path = IMAGE_DIR / f"{image_id}.png"
    if not path.is_file():
        raise AppError("B0703", "Illustration not found.")
    return FileResponse(path, media_type="image/png", filename="explanation.png")

def cleanup_expired(now: float | None = None) -> int:
    """Delete  illustrations older than image_ttl?_seconds(); returh the number removed"""
    if not IMAGE_DIR.is_dir():
        return 0
    now = time.time() if now is None else now
    cutoff  = now - image_ttl_seconds()
    removed = 0
    for path in IMAGE_DIR.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime <= cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            logger.warning(f"Failed to delete expired illustration {path}")

    if removed:
        logger.info(f"Removed {removed} expired illustrations")
    return removed


async def generate_illustration_async(question: str, answer: str, context: str) -> str:
    """Generate an illustration without blocking the event loop."""
    image_bytes = await asyncio.to_thread(_generate_image_bytes, question, answer, context)
    return _store_image(image_bytes)
