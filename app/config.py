"""Application settings.

Two sources are combined:

* ``.env`` / environment variables (``Settings``): secrets, provider URLs and
  timeouts, the default embedding provider/model, storage paths and limits.
* ``storage/runtime_config.json``: the chat/image/vision/embedding provider, model and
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
    # Vision model that describes images in course documents at indexing time, so
    # figures become searchable. "" = off (images keep caption-only text). It uses
    # the chat API key of its provider; there is no fallback to the chat model.
    vision_provider: str = Field(default="", validation_alias="MOODLE_RUNTIME_VISION_PROVIDER")
    vision_model: str = Field(default="", validation_alias="MOODLE_RUNTIME_VISION_MODEL")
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
    # Moodle-managed vision keys (llm_provider.vision_api_key); when blank, vision uses
    # the chat key for that provider (Moodle, then .env), as before.
    vision_openai_api_key: str = ""
    vision_gemini_api_key: str = ""

    # Environment credentials remain as fallback for existing deployments.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embed_model: str = "text-embedding-3-small"
    openai_timeout_seconds: int = 120
    # No sampling temperature is sent to any provider; each model uses its own default.
    openai_max_completion_tokens: int = 0

    gemini_api_key: str = ""
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_embed_dimensions: int = 768
    gemini_timeout_seconds: int = 120
    gemini_max_output_tokens: int = 0
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_timeout_seconds: int = 180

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
    # Drop retrieved chunks whose cosine distance is above this value, so off-topic
    # questions get the no-context reply. Unset = use the calibrated default for the
    # active embedding model (see CALIBRATED_MAX_DISTANCE); 0 = disabled.
    retrieval_max_distance: float | None = None
    # RAG graph limits. Total retrieval attempts per question (first search plus
    # rewritten retries), hard-capped at 3; and the timeout for the auxiliary
    # classify/rewrite LLM calls, after which the graph falls back to defaults.
    rag_max_retrieval_attempts: int = 2
    rag_aux_timeout_seconds: float = 20
    # Document figures (see figure_relevance): candidates come from the image
    # index (search over vision descriptions, captions, visible and nearby text)
    # and from the retrieved passages' own page/section. Each candidate is judged
    # separately (one LLM or vision call per figure, rag_figure_concurrency at a
    # time); only direct illustrations or supporting evidence with at least
    # rag_figure_min_confidence are offered to the model. Off = no figures at all
    # (figures are never offered unjudged). A failed check rejects that figure.
    rag_figure_check: bool = True
    rag_figure_candidates: int = 6
    rag_figure_min_confidence: float = 0.7
    rag_figure_concurrency: int = 3
    # Image-index hits farther than this cosine distance are not candidates
    # (0 = the text relevance threshold applies; unset/negative = no limit).
    rag_figure_max_distance: float = 0.0
    # Cascade: a text judge verdict is final when it is a clear match (confidence
    # at least rag_figure_clear_confidence) or a clear mismatch (unrelated or
    # contextual at rag_figure_min_confidence or more); anything else goes to the
    # vision judge when a vision model is configured (otherwise it is rejected
    # unless it already meets rag_figure_min_confidence).
    rag_figure_clear_confidence: float = 0.85
    # Local pre-filter: an image-index hit farther than this many times the
    # distance threshold, with no keyword or word overlap, is dropped (0 = off).
    rag_figure_prefilter_distance_factor: float = 1.3
    # Verdict cache, scoped to course + student + chat session (needs session_id in
    # the chat request; without one nothing is cached). Hours, capped at 12.
    rag_figure_cache_hours: float = 12.0
    # /notes study sheets. A sheet is generated only when at least this many
    # relevant chunks and characters were retrieved; otherwise the student is
    # asked before the search is widened to notes_expanded_top_k chunks (capped
    # at 20, still within the same course).
    notes_min_chunks: int = 3
    notes_min_context_chars: int = 1200
    notes_expanded_top_k: int = 20
    # /notes material selection: one LLM call reads the course's own document list
    # (filenames and headings, at most notes_catalogue_chars) and picks up to
    # notes_max_documents documents or sections, and whether the request is broad
    # (whole documents) or focused (matching sections). It can only pick from that
    # course-scoped list and fails open to vector search alone.
    notes_document_selection: bool = True
    notes_catalogue_chars: int = 12000
    notes_max_documents: int = 6
    # Gathered material is sent to the model in batches of at most notes_batch_chars;
    # more than one batch is condensed per batch and then combined (one more call).
    # At most notes_max_batches batches: lower-priority material beyond that is left out.
    notes_batch_chars: int = 24000
    notes_max_batches: int = 4
    # Figures offered to the sheet: images on the gathered pages or found by image
    # search, kept when their vector is within notes_figure_max_distance (cosine) of
    # a gathered chunk (0 = the text relevance threshold; negative = no limit),
    # nearest first. No LLM judge calls; the sheet writer decides where each goes.
    notes_max_figures: int = 6
    notes_figure_max_distance: float = 0.0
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
    illustration_ttl_minutes: int = 60
    generated_files_cleanup_seconds: int = 300
    # How long a "widen the search?" confirmation stays valid.
    pending_action_ttl_minutes: int = 30
    retrieval_workers: int = 64
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_upload_mb: int = 20
    max_pages: int = 300
    max_chunks: int = 2000
    # Background indexing (POST /documents/index-jobs): worker threads, how many
    # jobs may wait (more is 429), and how long finished job records are kept.
    # Image understanding at indexing time (see image_descriptions): at most this
    # many new vision analyses per document (the rest stay "pending" and are
    # analysed by the next refresh/reindex), how many vision requests run at
    # once, and retries for temporary provider failures (429/5xx/timeouts).
    vision_max_images_per_document: int = 200
    vision_concurrency: int = 2
    vision_retries: int = 2
    # Process-wide cap on vision requests in flight (all indexing jobs together), so
    # several documents indexed at once never exceed what the provider allows.
    vision_global_concurrency: int = 4
    # Image sent to the vision model (the stored PNG is never changed): photographs
    # are scaled to vision_photo_max_side and sent as JPEG; diagrams, charts and
    # text-heavy images keep up to vision_diagram_max_side as PNG so small labels
    # stay readable. Flat margins and transparency are removed.
    vision_photo_max_side: int = 1024
    vision_diagram_max_side: int = 1600
    vision_jpeg_quality: int = 85
    # Progressive context for image understanding (image_descriptions.analyse_with_context):
    # an image is first analysed with the text right around it on its page/slide
    # (level 1, up to vision_context_chars_1 characters each side, whole sentences),
    # then, while the model reports it cannot understand the figure, with wider text
    # (levels 2 and 3), at most vision_context_levels attempts; a level that adds no
    # new text is skipped (no identical request twice). A figure is retained only when
    # the analysis is confident (vision_min_confidence) and understood; otherwise it
    # is discarded (an original caption keeps it; see decide_retention).
    vision_context_levels: int = 3
    vision_context_chars_1: int = 300
    vision_context_chars_2: int = 700
    vision_context_chars_3: int = 1500
    vision_min_confidence: float = 0.7
    # PDF figure recovery (see figure_recovery): a page is rendered and sent to
    # the vision model only with evidence that a meaningful figure was missed: a
    # figure-like cluster of drawings (at least vision_recovery_min_drawings paths
    # and vision_recovery_min_region_share of the page) not covered by an
    # extracted picture, a "Figure N" caption without a picture, or a picture on
    # the page that could not be read. At most vision_recovery_max_pages pages.
    vision_page_recovery: bool = True
    vision_recovery_max_pages: int = 30
    vision_recovery_min_drawings: int = 8
    vision_recovery_min_region_share: float = 0.04
    # Size filtering of extracted images, applied before any vision call (see
    # document_images.screen_image). Both sides below image_skip_both_below: skipped.
    # A side below image_min_side: skipped when it looks like an icon (extreme
    # aspect ratio above image_max_aspect, or little detail: edge share below
    # image_icon_edge_share). Smallest side below image_small_side: skipped when
    # nearly detail-free (edge share below image_low_info_edge_share). An image
    # with caption/alt-text evidence is never skipped for size alone, only
    # for being unreadable or a flat colour.
    image_skip_both_below: int = 64
    image_min_side: int = 100
    image_small_side: int = 200
    image_max_aspect: float = 8.0
    image_icon_edge_share: float = 0.10
    image_low_info_edge_share: float = 0.015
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


class CredentialKeyError(RuntimeError):
    """The encryption key for stored provider credentials is missing, invalid or wrong.

    ``app_code`` is B0101 (key missing or invalid) or B0102 (a stored credential
    cannot be decrypted); see app/common/errors.py.
    """

    def __init__(self, message: str, app_code: str = "B0101"):
        super().__init__(message)
        self.app_code = app_code


def _runtime_fernet() -> Fernet:
    """Build the Fernet cipher from RUNTIME_CONFIG_ENCRYPTION_KEY, or raise RuntimeError."""
    key = os.getenv("RUNTIME_CONFIG_ENCRYPTION_KEY", "").strip()
    if not key:
        raise CredentialKeyError(
            "RUNTIME_CONFIG_ENCRYPTION_KEY is required to store provider credentials securely. "
            "Generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
        )
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise CredentialKeyError("RUNTIME_CONFIG_ENCRYPTION_KEY must be a valid Fernet key.") from exc


def encrypt_provider_secret(value: str) -> str:
    """Encrypt a provider API key for storage in the runtime config file."""
    return _runtime_fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_provider_secret(value: str) -> str:
    """Decrypt a stored provider API key; RuntimeError if the encryption key is wrong."""
    try:
        return _runtime_fernet().decrypt(value.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError, UnicodeEncodeError) as exc:
        raise CredentialKeyError(
            "Stored provider credential cannot be decrypted. Check RUNTIME_CONFIG_ENCRYPTION_KEY.",
            "B0102",
        ) from exc


# Runtime-config fields Moodle may override, and where its encrypted keys go.
_RUNTIME_FIELDS = {"llm_provider", "llm_model", "image_model", "image_provider", "reuse_chat_api_key",
                   "embedding_reuse_chat_api_key", "vision_provider", "vision_model"}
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
    # Vision credentials too; without one, vision falls back to the chat key.
    ("vision_provider_api_keys", "openai", "vision_openai_api_key"),
    ("vision_provider_api_keys", "gemini", "vision_gemini_api_key"),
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
