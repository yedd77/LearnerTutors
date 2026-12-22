"""/explain illustrations: generate an image, store it, serve it via a signed URL."""
import asyncio
import base64
import hashlib
import hmac
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import requests
from fastapi import HTTPException
from fastapi.responses import FileResponse

from app.config import get_settings
from app.providers import api_usage

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "storage" / "illustrations"

logger = logging.getLogger(__name__)


def image_ttl_seconds() -> int:
    """How long an illustration (file and link) lives: ILLUSTRATION_TTL_MINUTES, at least a minute."""
    return max(60, get_settings().illustration_ttl_minutes * 60)


def cleanup_expired(now: float | None = None) -> int:
    """Delete stored illustrations older than the TTL; return how many were removed.

    Age is the PNG's modification time, which _store_image sets when it writes it.
    """
    if not IMAGE_DIR.is_dir():
        return 0
    now = time.time() if now is None else now
    ttl = image_ttl_seconds()
    removed = 0
    for path in IMAGE_DIR.glob("*.png"):
        try:
            if now - path.stat().st_mtime > ttl:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue                      # removed meanwhile or locked; the next sweep retries
    if removed:
        logger.info("illustration.cleanup removed=%s", removed)
    return removed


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


def _selected_image_key(settings: Any) -> str:
    """Return the API key for the image provider: the image key, or the chat key if reuse is on."""
    provider = (settings.image_provider or "openai").lower()
    if provider not in {"openai", "gemini"}:
        raise RuntimeError(f"Unsupported image generation provider: {provider}")

    if settings.reuse_chat_api_key:
        if settings.llm_provider != provider:
            raise RuntimeError(
                "The chat API key can only be reused when chat and image providers match."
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
        raise RuntimeError(
            f"No {credential_name} image API key is configured. Enter an image-provider key "
            "or enable reuse of the matching chat-provider key."
        )
    return key


def _generate_openai_image(prompt: str, settings: Any, api_key: str,
                           quality: str = "medium") -> bytes:
    """Generate a 1024x1024 PNG with the OpenAI images API and return its bytes."""
    if not settings.image_model:
        raise RuntimeError("Image generation model is not configured in Moodle settings.")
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
        raise RuntimeError(f"OpenAI image generation returned HTTP {status}: {detail}") from exc
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"OpenAI image generation failed: {exc}") from exc


def _generate_gemini_image(prompt: str, settings: Any, api_key: str) -> bytes:
    """Generate an image with a Gemini image-capable model and return the first image's bytes."""
    if not settings.image_model:
        raise RuntimeError("Image generation model is not configured in Moodle settings.")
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
        raise RuntimeError("Gemini returned no image data. Check that the selected model supports image output.")
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Gemini image generation failed: {type(exc).__name__}: {exc}") from exc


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
    raise RuntimeError(f"Unsupported image generation provider: {provider}")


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
        raise RuntimeError(f"Unsupported image generation provider: {provider}")
    if not image_bytes:
        raise RuntimeError("Image provider returned an empty image.")
    return len(image_bytes)


def _store_image(image_bytes: bytes) -> str:
    """Save the PNG under a random ID and return a signed URL valid for image_ttl_seconds()."""
    if not image_bytes:
        raise RuntimeError("Image provider returned an empty image.")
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
        raise HTTPException(404, "Illustration not found.")
    now = int(time.time())
    if expires < now or expires > now + image_ttl_seconds() + 60:
        raise HTTPException(403, "Illustration link expired.")
    expected = _signature(image_id, expires)
    if not hmac.compare_digest(signature, expected):
        raise HTTPException(403, "Invalid illustration signature.")
    path = IMAGE_DIR / f"{image_id}.png"
    if not path.is_file():
        raise HTTPException(404, "Illustration not found.")
    return FileResponse(path, media_type="image/png", filename="explanation.png")


async def generate_illustration_async(question: str, answer: str, context: str) -> str:
    """Generate an illustration without blocking the event loop."""
    image_bytes = await asyncio.to_thread(_generate_image_bytes, question, answer, context)
    return _store_image(image_bytes)
