"""Pydantic request and response models for the public API."""
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from app.tools.flashcards import FlashcardDeck
from app.tools.practice_quiz import PracticeQuiz

class ChatHistoryMessage(BaseModel):
    """One earlier turn of the conversation, as sent by Moodle."""
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    """Body of ``POST /api/v1/chat``.

    ``course_id``/``user_id`` come from Moodle, which has already checked the
    user's access. ``tool_id`` selects a prompt tool explicitly; otherwise the
    question text is routed (see prompt_router).
    """
    question: str = Field(min_length=2, max_length=4000)
    course_id: int = Field(gt=0)
    user_id: int = Field(gt=0)
    include_course_documents: bool = True
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=12)
    tool_id: str | None = Field(default=None, max_length=80)
    # Moodle must explicitly supply the administrator-selected generation model.
    provider: Literal["openai", "gemini", "ollama"]
    model: str = Field(min_length=1, max_length=160)
    # Optional model Moodle wants tried once when the primary one is temporarily
    # unavailable (429, 5xx, timeout, connection error). Send both or neither.
    fallback_provider: Literal["openai", "gemini", "ollama"] | None = None
    fallback_model: str | None = Field(default=None, max_length=160)
    # Answer to an earlier ``pending_action`` (e.g. "widen the /notes search?").
    # Only this explicit pair counts as consent; a free-text "yes" is a normal message.
    pending_action_token: str | None = Field(default=None, max_length=4096)
    pending_decision: Literal["approve", "decline"] | None = None
    # Tool ids this request must never use, e.g. ["exam_generation"] when Moodle has
    # turned /exam off for the user in this course. Omitted or [] changes nothing.
    disabled_tools: list[str] = Field(default_factory=list, max_length=20)
    # Optional id of the student's chat session (e.g. Moodle's conversation id). It only
    # scopes a short-lived cache of figure-relevance verdicts together with course_id and
    # user_id; it never grants access. Without it nothing is cached across requests.
    session_id: str | None = Field(default=None, max_length=100)

    @field_validator("disabled_tools")
    @classmethod
    def known_disableable_tools(cls, value: list[str]) -> list[str]:
        """Only known tool ids (max 80 chars each); "ask" is the fallback and cannot be disabled.

        Ids of removed tools (REMOVED_TOOL_IDS) are dropped silently.
        """
        from app.prompts.prompt_registry import REMOVED_TOOL_IDS, TOOLS

        cleaned = []
        for item in value:
            tool_id = item.strip()
            if tool_id in REMOVED_TOOL_IDS:
                continue
            if len(tool_id) > 80 or tool_id not in TOOLS:
                raise ValueError(f"Unsupported tool_id in disabled_tools: {tool_id[:80]}")
            if tool_id == "ask":
                raise ValueError("The 'ask' tool cannot be disabled.")
            cleaned.append(tool_id)
        return list(dict.fromkeys(cleaned))

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        """Trim the question and reject whitespace-only input."""
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value

    @field_validator("model")
    @classmethod
    def clean_model(cls, value: str) -> str:
        """Trim the model name and reject whitespace-only input."""
        value = value.strip()
        if not value:
            raise ValueError("A generation model must be selected in Moodle settings.")
        return value

    @model_validator(mode="after")
    def fallback_pair(self) -> "ChatRequest":
        """Require fallback_provider and fallback_model together; blank model means none."""
        if self.fallback_model is not None:
            self.fallback_model = self.fallback_model.strip() or None
        if (self.fallback_provider is None) != (self.fallback_model is None):
            raise ValueError("Send both fallback_provider and fallback_model, or neither.")
        if (self.pending_action_token is None) != (self.pending_decision is None):
            raise ValueError("Send both pending_action_token and pending_decision, or neither.")
        return self


class SourceItem(BaseModel):
    """A cited document page. ``markers`` lists the [S1..Sn] labels used in the answer."""
    document_id: str
    filename: str
    page: int | None = None
    chunk_id: str
    excerpt: str
    markers: list[str]
    # Chat answers: True when the answer cites one of ``markers`` ("Sources"), False when
    # the page was only retrieved ("Also read"). None where inline citations don't apply.
    cited: bool | None = None


class ChatResponse(BaseModel):
    """Chat answer with its sources; ``retrieved_contexts`` are the chunk texts used."""
    answer: str
    sources: list[SourceItem]
    retrieved_chunks: int = 0
    retrieved_contexts: list[str] = Field(default_factory=list)
    illustration_url: str | None = None
    # Set when a downloadable file (e.g. a /notes study sheet PDF) was generated.
    download: "DownloadItem | None" = None
    # Set when the assistant needs the student's explicit approval to continue.
    pending_action: "PendingAction | None" = None
    # Figures from the course documents behind the answer; omitted when there are none.
    images: "list[ImageItem] | None" = None
    # /quiz: 10 multiple-choice questions Moodle renders as an interactive card.
    quiz: "PracticeQuiz | None" = None
    # /flashcards: a revision deck Moodle renders as interactive flip cards.
    flashcards: "FlashcardDeck | None" = None

    @model_serializer(mode="wrap")
    def _omit_absent_extras(self, handler):
        """Leave ``download``/``pending_action``/``images``/``quiz``/``flashcards`` out when
        unset or empty, so every other reply is serialised exactly as before these fields existed."""
        data = handler(self)
        for key in ("download", "pending_action", "images", "quiz", "flashcards"):
            if not data.get(key):
                data.pop(key, None)
        return data


class ImageItem(BaseModel):
    """A figure from a course document.

    ``placed`` means the answer contains ``[marker]`` (e.g. ``[IMG1]``) where the
    figure belongs. Only placed figures are returned, after an LLM check that
    the figure helps answer the question; ``placed`` is therefore always true
    and kept for compatibility. Moodle fetches the PNG from ``path`` (relative to
    the backend URL) with the API key, after checking the user's course access.
    """
    marker: str
    image_id: str
    document_id: str
    filename: str
    page: int | None = None
    caption: str
    placed: bool
    path: str


class DownloadItem(BaseModel):
    """A temporary generated file. Moodle fetches it from
    ``GET /api/v1/generated-files/{file_id}?course_id=..&user_id=..`` with the API key."""
    file_id: str
    filename: str
    content_type: str = "application/pdf"
    expires_at: int          # Unix time; the file is deleted after this
    ttl_minutes: int
    pages: int


class PendingAction(BaseModel):
    """A question the student must explicitly approve or decline.

    Send ``token`` back as ``pending_action_token`` with ``pending_decision``.
    """
    type: Literal["expand_notes_search", "expand_quiz_scope"]
    token: str
    expires_at: int
    approve_label: str
    decline_label: str


ChatResponse.model_rebuild()  # resolve the forward references above


class IndexJobResponse(BaseModel):
    """A background indexing job (``POST /documents/index-jobs``, ``GET /documents/index-jobs/{id}``).

    ``status``: queued, processing, ready, failed or cancelled. ``stage`` names
    the current step (queued, starting, extracting, analysing, finding figures,
    describing, embedding, images, suggestions, done, failed, cancelled,
    interrupted) and ``progress``
    is 0-100. On failure ``error`` is a client-safe message and ``error_code``
    the HTTP status the synchronous endpoint would have returned. ``code`` is
    the error code (e.g. ``B0308-422``, see app/common/errors.py) and ``display``
    the text Moodle shows for it; both are None unless the job failed or was
    cancelled (and for jobs recorded before error codes existed). ``result``
    is the ``IndexResponse`` body once ready. Timestamps are ISO-8601 UTC.
    """
    job_id: str
    document_id: str
    course_id: int
    filename: str
    status: str
    stage: str
    progress: int
    error: str | None = None
    error_code: int | None = None
    code: str | None = None
    display: str | None = None
    result: dict | None = None
    created_at: str
    updated_at: str

    @model_validator(mode="after")
    def display_text(self) -> "IndexJobResponse":
        """``display`` is derived from ``code``: "Backend returned error code B0308-422"."""
        from app.common.errors import display

        self.display = display(self.code) if self.code else None
        return self


class IndexResponse(BaseModel):
    """Result of indexing a document, including any generated starter suggestions.

    A past exam paper (``document_role="past_exam"``) is not embedded
    (``indexed_chunks`` is 0); ``exam_blueprint`` describes the structure that
    was detected. Both fields are omitted for ordinary course material.
    """
    document_id: str
    filename: str
    course_id: int
    indexed_chunks: int
    status: str
    suggestions: list[str] = Field(default_factory=list)
    document_role: str | None = None
    exam_blueprint: "ExamBlueprintSummary | None" = None

    @model_serializer(mode="wrap")
    def _omit_absent_extras(self, handler):
        """Leave the past-paper fields out for ordinary uploads (response unchanged)."""
        data = handler(self)
        for key in ("document_role", "exam_blueprint"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ExamBlueprintSummary(BaseModel):
    """What the backend detected in a past paper: the structure as data plus a
    plain-text description Moodle can show the lecturer. No question text."""
    description: str
    question_count: int
    total_marks: float | None = None
    duration_minutes: int | None = None
    sections: list[dict]


IndexResponse.model_rebuild()  # resolve the ExamBlueprintSummary forward reference


class CourseDataDeleteResponse(BaseModel):
    """Result of ``DELETE /courses/{course_id}/data``: what was removed for the course.

    ``deleted_documents`` counts distinct document ids that had anything removed in
    any store. ``deleted_chunks`` are text chunks and ``deleted_image_records`` image
    search records, across every embedding collection; ``deleted_images`` are stored
    figure files. A course with nothing stored returns all zeros.
    """
    course_id: int
    status: Literal["deleted"] = "deleted"
    deleted_documents: int = 0
    deleted_chunks: int = 0
    deleted_image_records: int = 0
    deleted_images: int = 0
    deleted_blueprints: int = 0
    cancelled_jobs: int = 0
    deleted_job_records: int = 0
    deleted_generated_files: int = 0


class DeleteResponse(BaseModel):
    """Result of deleting a document's vectors."""
    document_id: str
    deleted_chunks: int
    status: str
