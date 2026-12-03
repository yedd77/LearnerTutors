"""Immutable per-request access scope passed to the graph as runtime context."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RagContext:
    """Per-request access scope and model selection.

    Passed as LangGraph runtime context, never as state: nodes and model output
    can change what text is searched for, but never who or which course the
    search is for.
    """
    course_id: int
    user_id: int
    include_course_documents: bool
    request_id: str
    provider: str
    model: str
    # Model tried once if the primary one is temporarily unavailable (from Moodle).
    fallback_provider: str | None = None
    fallback_model: str | None = None
    # The student's chat session, for scoping cached figure verdicts (never for access).
    session_id: str | None = None

    @property
    def fallback(self) -> tuple[str, str] | None:
        """``(provider, model)`` to fall back to, or None when Moodle sent none."""
        if self.fallback_provider and self.fallback_model:
            return self.fallback_provider, self.fallback_model
        return None
