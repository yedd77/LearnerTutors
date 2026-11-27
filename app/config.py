"""Application settings.

Two sources are combined:

* ``.env`` / environment variables (``Settings``): secrets, provider URLs and
  timeouts, the default embedding provider/model, storage paths and limits.
* ``storage/runtime_config.json``: the chat/image/embedding provider, model and
  Fernet-encrypted API keys that Moodle pushes via ``POST /admin/config``. A
  Moodle embedding selection overrides ``EMBEDDING_PROVIDER``/``EMBEDDING_MODEL``;
  without one, the ``.env`` embedding settings apply.
  ``get_settings()`` re-reads it whenever the file changes, so every worker
  process picks up a new model or key on its next request.
"""
from pathlib import Path
import json
import logging
import os
import threading
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv
from cryptography.fernet import Fernet, InvalidToken

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
RUNTIME_CONFIG_PATH = ROOT / "storage" / "runtime_config.json"
logger = logging.getLogger(__name__)

# Relevance cut-offs measured per embedding model (provider, model). Distances are not
# comparable across embedding models, so unlisted models get no default threshold.
# text-embedding-3-small, 2026-11-16, 291 indexed chunks in 3 courses: on-topic best
# match 0.19-0.63, other-course topics 0.64-0.87, off-topic 0.77-0.94.
CALIBRATED_MAX_DISTANCE: dict[tuple[str, str], float] = {
    ("openai", "text-embedding-3-small"): 0.70,
}


class Settings(BaseSettings):
    """Configuration read from environment variables and ``.env`` (names are case-insensitive)."""
    app_name: str = "RAG Assistant API"
    app_env: str = "development"
    log_level: str = "INFO"
    log_prompts: bool = False
    # Shared Moodle-to-FastAPI secret. Source it only from the backend environment/.env.
    rag_api_key: str = Field(default="", validation_alias="RAG_API_KEY")

    # Text-generation selection is supplied by Moodle and persisted at runtime.
    llm_provider: str = Field(default="", validation_alias="MOODLE_RUNTIME_LLM_PROVIDER")
    llm_model: str = Field(default="", validation_alias="MOODLE_RUNTIME_LLM_MODEL")
    image_model: str = Field(default="", validation_alias="MOODLE_RUNTIME_IMAGE_MODEL")
    image_provider: str = Field(default="openai", validation_alias="MOODLE_RUNTIME_IMAGE_PROVIDER")
    reuse_chat_api_key: bool = Field(default=False, validation_alias="MOODLE_RUNTIME_REUSE_CHAT_API_KEY")
    # Embeddings use the chat key for their provider instead of a separate embedding key.
    embedding_reuse_chat_api_key: bool = Field(
        default=False, validation_alias="MOODLE_RUNTIME_EMBEDDING_REUSE_CHAT_API_KEY")
    image_openai_api_key: str = ""
    image_gemini_api_key: str = ""
    # Moodle-managed embedding keys; when blank, embeddings use the chat key for
    # that provider (Moodle, then .env), as before.
    embedding_openai_api_key: str = ""
    embedding_gemini_api_key: str = ""

    # Environment credentials remain as fallback for existing deployments.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embed_model: str = "text-embedding-3-small"
    openai_timeout_seconds: int = 120
    # Sampling temperature per provider; a negative value sends none (provider default).
    # A model that rejects the value (e.g. OpenAI reasoning models) is retried once
    # without it and then keeps using its own default (see llm_provider).
    openai_temperature: float = 0.5
    openai_max_completion_tokens: int = 0

    gemini_api_key: str = ""
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_embed_dimensions: int = 768
    gemini_timeout_seconds: int = 180
    gemini_temperature: float = 0.5
    gemini_max_output_tokens: int = 0
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_timeout_seconds: int = 180
    ollama_temperature: float = 0.5

    # LangSmith tracing would send student questions and course content to a
    # third party, so it stays off unless explicitly enabled.
    langsmith_tracing: bool = False

    # Defaults; Moodle can override both at runtime (see _runtime_overrides).
    embedding_provider: str = "openai"
    embedding_model: str = ""

    chroma_path: str = "./storage/chroma"
    chroma_collection: str = "ragassistant_chunks"
    # Passages given to the model per question (tools may override, see prompt_registry).
    top_k: int = 6
    # Hybrid retrieval: candidates fetched per query (dense and keyword each) before
    # fusion, reranking and the cut to top_k; capped at 50.
    retrieval_candidates: int = 20
    # The best N passages are merged with their neighbouring chunks.
    retrieval_neighbour_hits: int = 3
    # One LLM call reorders the candidates when more than top_k pass the
    # relevance threshold. Fails open to the fused order.
    rag_rerank: bool = True
    # /summarize and /studyguide read a whole document (or section) in order
    # when it fits in this many characters.
    summary_context_chars: int = 24000
    # Drop retrieved chunks whose cosine distance is above this value, so off-topic
    # questions get the no-context reply. Unset = use the calibrated default for the
    # active embedding model (see CALIBRATED_MAX_DISTANCE); 0 = disabled.
    retrieval_max_distance: float | None = None
    # RAG graph limits. Total retrieval attempts per question (first search plus
    # rewritten retries), hard-capped at 3; and the timeout for the auxiliary
    # classify/rewrite LLM calls, after which the graph falls back to defaults.
    rag_max_retrieval_attempts: int = 2
    rag_aux_timeout_seconds: float = 20
    # /notes study sheets. A sheet is generated only when at least this many
    # relevant chunks and characters were retrieved; otherwise the student is
    # asked before the search is widened to notes_expanded_top_k chunks (capped
    # at 20, still within the same course).
    notes_min_chunks: int = 3
    notes_min_context_chars: int = 1200
    notes_expanded_top_k: int = 20
    # /quiz practice quizzes (10 questions). Below these minimums the student is
    # asked whether to broaden the topic (the widened search reuses
    # notes_expanded_top_k, still within the same course).
    quiz_min_chunks: int = 4
    quiz_min_context_chars: int = 2000
    # /flashcards decks. Below these minimums the student gets an honest "not enough
    # material" reply instead of a deck.
    flashcards_min_chunks: int = 2
    flashcards_min_context_chars: int = 800
    # /exam papers in a course with past-paper blueprints. Below these minimums the
    # student gets an honest "not enough material" reply instead of a paper.
    exam_min_chunks: int = 4
    exam_min_context_chars: int = 2500
    # Generated files (study sheet and exam paper PDFs) are temporary: deleted after
    # this many minutes. Expired files are swept every generated_files_cleanup_seconds.
    study_sheet_ttl_minutes: int = 60
    exam_paper_ttl_minutes: int = 60
    generated_files_cleanup_seconds: int = 300
    # How long a "widen the search?" confirmation stays valid.
    pending_action_ttl_minutes: int = 30
    retrieval_workers: int = 64
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_upload_mb: int = 20
    max_pages: int = 300
    max_chunks: int = 2000
    # OCR for scanned PDF pages (pages with no text layer). Needs Tesseract
    # installed on the server (with the language data). Off by default; OCR is
    # slow (about 1-3 s per page), so use it with background indexing.
    pdf_ocr_enabled: bool = False
    pdf_ocr_language: str = "eng"
    pdf_ocr_dpi: int = 300
    pdf_ocr_max_pages: int = 50
    # Background indexing (POST /documents/index-jobs): worker threads, how many
    # jobs may wait (more is 429), and how long finished job records are kept.
    indexing_workers: int = 1
    indexing_queue_limit: int = 20
    index_job_ttl_hours: int = 24
    tunnel_url: str = "http://localhost:8000"

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def chroma_absolute_path(self) -> str:
        """Chroma directory as an absolute path (relative to the repo root), created if missing."""
        path = Path(self.chroma_path)
        if not path.is_absolute():
            path = ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    @property
    def resolved_retrieval_max_distance(self) -> float:
        """Effective relevance threshold; 0 means no filtering."""
        if self.retrieval_max_distance is not None:
            return max(0.0, self.retrieval_max_distance)
        key = (self.embedding_provider.lower(), self.resolved_embedding_model)
        return CALIBRATED_MAX_DISTANCE.get(key, 0.0)

    @property
    def relevance_filter_status(self) -> str:
        """``override`` (RETRIEVAL_MAX_DISTANCE set), ``calibrated`` or ``off``."""
        if self.retrieval_max_distance is not None:
            return "override" if self.retrieval_max_distance > 0 else "off"
        return "calibrated" if self.resolved_retrieval_max_distance > 0 else "off"

    @property
    def resolved_embedding_model(self) -> str:
        """``EMBEDDING_MODEL`` if set, otherwise the provider's default embedding model."""
        if self.embedding_model.strip():
            return self.embedding_model.strip()
        defaults = {
            "openai": self.openai_embed_model,
            "gemini": self.gemini_embed_model,
            "ollama": self.ollama_embed_model,
        }
        return defaults.get(self.embedding_provider.lower(), "")

    @property
    def embedding_identity(self) -> str:
        """``provider:model:dimension_tag``: vectors are comparable only within one identity.

        Chroma keeps one collection per identity, and a change requires re-indexing.
        Only Gemini has a configurable output dimension, so only it is tagged.
        Ollama nomic models get task prefixes (see embedding_provider), which
        changes their vectors, so they are tagged too.
        """
        provider = self.embedding_provider.lower()
        model = self.resolved_embedding_model
        dimension_tag = str(self.gemini_embed_dimensions) if provider == "gemini" else "default"
        if provider == "ollama" and "nomic-embed" in model.lower():
            dimension_tag += "+prefixed"
        return f"{provider}:{model}:{dimension_tag}"


_TRACING_ENV_VARS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")


def apply_tracing_policy(settings: "Settings | None" = None) -> None:
    """Force LangSmith tracing off unless LANGSMITH_TRACING is enabled in Settings.

    Call this at process start, before LangChain runs: langsmith caches the
    environment lookups.
    """
    settings = settings or Settings()
    if not settings.langsmith_tracing:
        for name in _TRACING_ENV_VARS:
            os.environ[name] = "false"


def _runtime_fernet() -> Fernet:
    """Build the Fernet cipher from RUNTIME_CONFIG_ENCRYPTION_KEY, or raise RuntimeError."""
    key = os.getenv("RUNTIME_CONFIG_ENCRYPTION_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "RUNTIME_CONFIG_ENCRYPTION_KEY is required to store provider credentials securely. "
            "Generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
        )
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise RuntimeError("RUNTIME_CONFIG_ENCRYPTION_KEY must be a valid Fernet key.") from exc


def encrypt_provider_secret(value: str) -> str:
    """Encrypt a provider API key for storage in the runtime config file."""
    return _runtime_fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_provider_secret(value: str) -> str:
    """Decrypt a stored provider API key; RuntimeError if the encryption key is wrong."""
    try:
        return _runtime_fernet().decrypt(value.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError, UnicodeEncodeError) as exc:
        raise RuntimeError(
            "Stored provider credential cannot be decrypted. Check RUNTIME_CONFIG_ENCRYPTION_KEY."
        ) from exc


# Runtime-config fields Moodle may override, and where its encrypted keys go.
_RUNTIME_FIELDS = {"llm_provider", "llm_model", "image_model", "image_provider", "reuse_chat_api_key",
                   "embedding_reuse_chat_api_key"}
_RUNTIME_KEY_FIELDS = (
    # Moodle-managed chat credentials take precedence over environment values.
    ("provider_api_keys", "openai", "openai_api_key"),
    ("provider_api_keys", "gemini", "gemini_api_key"),
    # Image credentials are stored separately from chat credentials.
    ("image_provider_api_keys", "openai", "image_openai_api_key"),
    ("image_provider_api_keys", "gemini", "image_gemini_api_key"),
    # Embedding credentials too; without one, embeddings fall back to the chat key.
    ("embedding_provider_api_keys", "openai", "embedding_openai_api_key"),
    ("embedding_provider_api_keys", "gemini", "embedding_gemini_api_key"),
)
EMBEDDING_PROVIDERS = ("openai", "gemini", "ollama")


def _runtime_overrides(values: Any) -> dict[str, Any]:
    """Turn the parsed runtime config into Settings overrides, decrypting stored keys."""
    if not isinstance(values, dict):
        raise ValueError("Runtime configuration must be a JSON object.")
    overrides = {key: value for key, value in values.items() if key in _RUNTIME_FIELDS}
    # A Moodle embedding selection replaces both .env values; a blank model means
    # the provider's default. No (or an unknown) provider leaves .env in charge.
    if values.get("embedding_provider") in EMBEDDING_PROVIDERS:
        overrides["embedding_provider"] = values["embedding_provider"]
        model = values.get("embedding_model")
        overrides["embedding_model"] = model.strip() if isinstance(model, str) else ""
    for section, provider, field in _RUNTIME_KEY_FIELDS:
        stored = values.get(section, {})
        encrypted = stored.get(provider) if isinstance(stored, dict) else None
        if encrypted:
            overrides[field] = decrypt_provider_secret(encrypted)
    return overrides


_settings_lock = threading.Lock()
_settings_cache: Settings | None = None
_settings_cache_mtime: int | None = None


def get_settings() -> Settings:
    """Load runtime settings and notice updates made by any FastAPI worker.

    Cached until the runtime config file's mtime changes. If the file cannot be
    read or decrypted, the error is logged and ``.env`` values are used alone.
    """
    global _settings_cache, _settings_cache_mtime
    try:
        current_mtime = RUNTIME_CONFIG_PATH.stat().st_mtime_ns
    except OSError:
        current_mtime = None

    with _settings_lock:
        if _settings_cache is not None and current_mtime == _settings_cache_mtime:
            return _settings_cache

        settings = Settings()
        if RUNTIME_CONFIG_PATH.is_file():
            try:
                values = json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
                overrides = _runtime_overrides(values)
                if overrides:
                    settings = settings.model_copy(update=overrides)
            except (OSError, ValueError, TypeError, InvalidToken, RuntimeError):
                # A bad encryption key should be visible to operators. Keep the
                # service process alive so health and authentication diagnostics work.
                logger.exception("Could not load runtime configuration.")

        _settings_cache = settings
        _settings_cache_mtime = current_mtime
        return settings


def reload_settings() -> Settings:
    """Drop this process's cached settings and load them again.

    Used right after writing the runtime config, where an unchanged mtime on a
    coarse clock would otherwise return the previous values.
    """
    global _settings_cache, _settings_cache_mtime
    with _settings_lock:
        _settings_cache = None
        _settings_cache_mtime = None
    return get_settings()
