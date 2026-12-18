"""/notes study sheets: the content model, the sufficiency check and LLM generation.

The LLM only produces a ``StudySheet`` (structured content); ``app.pdf``
renders it. Nothing here decides access: the retrieved chunks passed in were
already scoped to the request's course by the graph.
"""
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import Settings, get_settings
from app.prompts.prompt_builder import CORE_DIR, _fill, _read_prompt
from app.prompts.prompt_registry import PROMPT_DIR
from app.providers import llm_provider

NOTES_TOOL_ID = "note_making"
EXPAND_ACTION = "expand_notes_search"
PROMPT_FILE = PROMPT_DIR / "graph" / "study_sheet.md"
COMBINE_PROMPT_FILE = PROMPT_DIR / "graph" / "study_sheet_combine.md"

# Validation limits are deliberately looser than the prompt's guidance: content
# is never cut silently, and there is no per-item word cap (explanations matter
# more than brevity). They only bound one item so it always fits a PDF column;
# a long sheet simply gets more pages and the student is told
# (see app.pdf.study_sheet).
_NAME = 200          # a term, concept, process, group or column name
_TEXT = 1200         # one explanation, meaning, step or detail
_CELL = 500          # one comparison cell
_ITEMS = 30
_STEPS = 20

# Sections, in reading order. The model fills only the ones the material
# supports; the others stay empty and are not rendered.
SECTIONS = ("learning_objectives", "key_concepts", "definitions", "processes", "classifications",
            "comparisons", "examples", "formulas", "important_details", "summary")
FIGURE_SECTIONS = ("key_concepts", "definitions", "processes", "classifications", "comparisons",
                   "examples", "formulas", "important_details")
FigureSection = Literal["key_concepts", "definitions", "processes", "classifications",
                        "comparisons", "examples", "formulas", "important_details"]

# How much the prompt asks for. No item counts or word caps: the model covers
# what the material supports, concisely. A focused topic usually fits about a
# page; a broad request (a whole chapter, week or course) may run several pages.
LENGTH_RULES = {
    "focused": ("Length: this is a focused topic. Cover it completely but stay on the topic; "
                "usually this is about one page of notes, more only when the material genuinely "
                "needs it."),
    "broad": ("Length: this is a broad request (such as a whole chapter, week, lecture or course). "
              "Cover every major topic in the material, in the lecturer's order, using the "
              "sections that fit each topic. The notes may run over several pages; still keep "
              "each item concise and leave out minor supporting detail."),
}


def _clean(value: str) -> str:
    """Collapse whitespace."""
    return " ".join(str(value).split())


def _clean_list(items: list[str], limit: int) -> list[str]:
    """Drop blank entries; reject over-long ones (they would not fit a PDF column)."""
    cleaned = [_clean(item) for item in items if _clean(item)]
    if any(len(item) > limit for item in cleaned):
        raise ValueError(f"Entry longer than {limit} characters.")
    return cleaned


class _Tidy(BaseModel):
    """Collapse whitespace in every plain string field of a section item."""

    @field_validator("*", mode="before")
    @classmethod
    def _tidy_strings(cls, value):
        return _clean(value) if isinstance(value, str) else value


class Concept(_Tidy):
    """A core idea and what it means / how it works, as the material explains it."""
    name: str = Field(min_length=1, max_length=_NAME)
    explanation: str = Field(default="", max_length=_TEXT)


class Definition(_Tidy):
    """A term and its meaning, as given in the course material."""
    term: str = Field(min_length=1, max_length=_NAME)
    meaning: str = Field(min_length=1, max_length=_TEXT)


class Process(_Tidy):
    """A process, mechanism, algorithm or procedure as ordered steps."""
    name: str = Field(min_length=1, max_length=_NAME)
    steps: list[str] = Field(min_length=1, max_length=_STEPS)
    note: str = Field(default="", max_length=_TEXT)     # e.g. when it applies, or what it produces

    @field_validator("steps")
    @classmethod
    def _tidy_steps(cls, steps: list[str]) -> list[str]:
        cleaned = _clean_list(steps, _TEXT)
        if not cleaned:
            raise ValueError("A process needs at least one step.")
        return cleaned


class ClassGroup(_Tidy):
    """One category of a classification."""
    name: str = Field(min_length=1, max_length=_NAME)
    description: str = Field(default="", max_length=_TEXT)


class Classification(_Tidy):
    """How the material divides something into types or categories."""
    name: str = Field(min_length=1, max_length=_NAME)        # what is classified
    basis: str = Field(default="", max_length=_NAME)         # the criterion, when stated
    groups: list[ClassGroup] = Field(min_length=1, max_length=_ITEMS)


class ComparisonRow(_Tidy):
    """One aspect compared across the items, one value per item."""
    aspect: str = Field(min_length=1, max_length=_NAME)
    values: list[str] = Field(min_length=1, max_length=6)

    @field_validator("values")
    @classmethod
    def _tidy_values(cls, values: list[str]) -> list[str]:
        values = [_clean(v) for v in values]
        if any(len(v) > _CELL for v in values):
            raise ValueError(f"Comparison cell longer than {_CELL} characters.")
        return values


class Comparison(_Tidy):
    """Two to six things compared aspect by aspect (a small table)."""
    title: str = Field(default="", max_length=_NAME)
    items: list[str] = Field(min_length=2, max_length=6)
    rows: list[ComparisonRow] = Field(min_length=1, max_length=_ITEMS)

    @field_validator("items")
    @classmethod
    def _tidy_items(cls, items: list[str]) -> list[str]:
        return _clean_list(items, _NAME)

    @model_validator(mode="after")
    def _align(self) -> "Comparison":
        """One value per item: missing cells become empty, extra cells are dropped.

        Lenient on purpose, so one ragged row does not fail the whole sheet.
        """
        if len(self.items) < 2:
            raise ValueError("A comparison needs at least two items.")
        width = len(self.items)
        for row in self.rows:
            row.values = (row.values + [""] * width)[:width]
        self.rows = [row for row in self.rows if any(row.values)]
        if not self.rows:
            raise ValueError("A comparison needs at least one filled row.")
        return self


class Formula(_Tidy):
    """A formula in plain text and what it means."""
    expression: str = Field(min_length=1, max_length=300)
    meaning: str = Field(default="", max_length=_TEXT)


class SheetFigure(BaseModel):
    """A document figure the sheet shows: its [IMGn] marker and the item it illustrates."""
    marker: str = Field(min_length=1, max_length=12)
    section: FigureSection
    after_item: int | None = Field(default=None, ge=0, le=100)

    @field_validator("marker")
    @classmethod
    def _tidy_marker(cls, value: str) -> str:
        """Accept "[IMG2]" or "img2"; anything that is not IMG<number> is rejected."""
        marker = re.sub(r"[\[\]\s]+", "", value).upper()
        if not re.fullmatch(r"IMG\d{1,3}", marker):
            raise ValueError("Figure marker must look like IMG1.")
        return marker


class StudySheet(BaseModel):
    """Content of one study sheet. Every section is optional: the model fills only
    the sections the course material supports."""
    title: str = Field(min_length=1, max_length=160)
    coverage: Literal["sufficient", "limited"]
    overview: str = Field(default="", max_length=1500)
    learning_objectives: list[str] = Field(default_factory=list, max_length=_ITEMS)
    key_concepts: list[Concept] = Field(default_factory=list, max_length=_ITEMS)
    definitions: list[Definition] = Field(default_factory=list, max_length=_ITEMS)
    processes: list[Process] = Field(default_factory=list, max_length=12)
    classifications: list[Classification] = Field(default_factory=list, max_length=12)
    comparisons: list[Comparison] = Field(default_factory=list, max_length=8)
    examples: list[str] = Field(default_factory=list, max_length=_ITEMS)
    formulas: list[Formula] = Field(default_factory=list, max_length=_ITEMS)
    important_details: list[str] = Field(default_factory=list, max_length=_ITEMS)
    summary: list[str] = Field(default_factory=list, max_length=_ITEMS)
    # Figures offered as [IMGn] in the material; markers are checked against what
    # was offered by the graph before anything is rendered.
    figures: list[SheetFigure] = Field(default_factory=list, max_length=12)

    @field_validator("title", "overview")
    @classmethod
    def _tidy_text(cls, value: str) -> str:
        """Collapse whitespace in single-text fields."""
        return _clean(value)

    @field_validator("learning_objectives", "examples", "important_details", "summary")
    @classmethod
    def _tidy_items(cls, items: list[str]) -> list[str]:
        """Drop blank bullets and reject over-long ones."""
        return _clean_list(items, _TEXT)

    def has_content(self) -> bool:
        """True when there is anything to put on the page besides the title."""
        return bool(self.overview or any(getattr(self, key) for key in SECTIONS))


def is_notes(tool_id: str) -> bool:
    """True for the /notes tool."""
    return tool_id == NOTES_TOOL_ID


def enough_material(matches: list[dict], settings: Settings | None = None) -> bool:
    """Deterministic minimum before any LLM call: enough relevant chunks and text."""
    settings = settings or get_settings()
    chars = sum(len(match.get("text", "")) for match in matches)
    # Merged passages (neighbour expansion) count every chunk they contain.
    chunks = sum(int(match.get("chunk_count", 1)) for match in matches)
    return (chunks >= max(1, settings.notes_min_chunks)
            and chars >= max(0, settings.notes_min_context_chars))


def expanded_top_k(settings: Settings | None = None) -> int:
    """top_k for a widened search (the vector store caps it at 20)."""
    return max(1, min(20, (settings or get_settings()).notes_expanded_top_k))


def _system() -> str:
    grounding = CORE_DIR / "grounding.md"
    rules = _read_prompt(str(grounding)) if grounding.is_file() else ""
    return ("You write accurate, concise revision content for university students. "
            "Return only valid JSON.\n\n" + rules).strip()


def _part_note(part: tuple[int, int] | None) -> str:
    """Prompt note for one batch of a long request (empty for a single call)."""
    if not part:
        return ""
    number, total = part
    return (f"\nThis is part {number} of {total} of the material for this request, in course "
            "order. Write a partial sheet for this part only: capture every important item it "
            "contains. The parts are combined afterwards, so do not worry about topics that are "
            "missing from this part, and keep figures from this part only. Set coverage to "
            "\"limited\" only when this part has nothing useful for the request.\n")


def build_messages(question: str, context: str, history: str, scope: str = "focused",
                   part: tuple[int, int] | None = None) -> list[dict[str, str]]:
    """Messages for the structured study-sheet call: grounding rules plus the task prompt.

    ``scope`` ("broad" or "focused") sets the length budget; ``part`` is
    ``(number, total)`` when the material is one batch of several.
    """
    prompt = _fill(_read_prompt(str(PROMPT_FILE)), context=context, history=history,
                   question=question, length_rules=LENGTH_RULES.get(scope, LENGTH_RULES["focused"]),
                   part_note=_part_note(part))
    return [{"role": "system", "content": _system()}, {"role": "user", "content": prompt}]


async def generate_study_sheet(question: str, context: str, history: list[dict],
                               provider: str, model: str,
                               fallback: tuple[str, str] | None = None, scope: str = "focused",
                               part: tuple[int, int] | None = None) -> StudySheet:
    """Ask the configured model for the sheet content. Raises ProviderError on failure."""
    messages = build_messages(question, context, llm_provider._history_text(history), scope, part)
    return await llm_provider.generate_structured(messages, StudySheet, provider, model,
                                                  fallback=fallback)


def combine_messages(question: str, partials: list[StudySheet], history: str,
                     scope: str = "broad") -> list[dict[str, str]]:
    """Messages for merging the partial sheets of a batched request into one."""
    listing = "\n\n".join(f"### Part {i} of {len(partials)}\n{sheet.model_dump_json()}"
                          for i, sheet in enumerate(partials, 1))
    prompt = _fill(_read_prompt(str(COMBINE_PROMPT_FILE)), partials=listing, history=history,
                   question=question, length_rules=LENGTH_RULES.get(scope, LENGTH_RULES["broad"]))
    return [{"role": "system", "content": _system()}, {"role": "user", "content": prompt}]


async def combine_study_sheets(question: str, partials: list[StudySheet], history: list[dict],
                               provider: str, model: str,
                               fallback: tuple[str, str] | None = None,
                               scope: str = "broad") -> StudySheet:
    """Merge partial sheets (one per batch, in course order). Raises ProviderError on failure."""
    messages = combine_messages(question, partials, llm_provider._history_text(history), scope)
    return await llm_provider.generate_structured(messages, StudySheet, provider, model,
                                                  fallback=fallback)


def placed_figures(sheet: StudySheet, offered: list[dict]) -> list[dict]:
    """The offered figures the sheet uses, in order, each with its section and item.

    Unknown markers (never offered) and repeats are dropped, so the model can
    only show figures the graph found for this request.
    """
    by_marker = {figure["marker"]: figure for figure in offered}
    placed, seen = [], set()
    for figure in sheet.figures:
        source = by_marker.get(figure.marker)
        if source is None or figure.marker in seen:
            continue
        seen.add(figure.marker)
        placed.append({**source, "section": figure.section, "after_item": figure.after_item})
    return placed


# --------------------------------------------------------------------------- student messages
def _topic(question: str) -> str:
    """The request as a short topic phrase for messages."""
    topic = _clean(question).rstrip("?.! ")
    return topic if len(topic) <= 80 else topic[:77].rstrip() + "..."


def ask_to_expand_message(question: str) -> str:
    """Permission request shown when the first search found too little."""
    return (
        f"I found only limited information about \"{_topic(question)}\" in the course "
        "materials I searched, so a study sheet made from it would be incomplete.\n\n"
        "Would you like me to search more widely across this course's documents to "
        "create more complete notes?"
    )


def still_limited_message(question: str) -> str:
    """Honest reply when even the widened search found too little."""
    return (
        f"I searched more widely across this course's documents, but there still isn't "
        f"enough material about \"{_topic(question)}\" to make a reliable study sheet, so "
        "I haven't created one. Your lecturer may not have uploaded material on this topic "
        "yet. You could try a more specific or differently worded topic."
    )


def declined_message() -> str:
    """Reply when the student declines the widened search."""
    return ("No problem, I've cancelled that study sheet and nothing was generated. "
            "You can send /notes again with a different topic at any time.")


def expired_request_message() -> str:
    """Reply when an approval arrives for an expired or invalid pending request."""
    return ("That request has expired or is no longer valid, so I didn't run it. "
            "Please send your /notes request again.")


def ready_message(ttl_minutes: int, pages: int) -> str:
    """Success message shown with the Download PDF button."""
    if ttl_minutes % 60 == 0 and ttl_minutes >= 60:
        hours = ttl_minutes // 60
        period = f"{hours} hour" + ("s" if hours != 1 else "")
    else:
        period = f"{ttl_minutes} minute" + ("s" if ttl_minutes != 1 else "")
    pages_note = ""
    if pages > 1:
        pages_note = (f"\n\nThis topic needed {pages} pages to stay readable, so the sheet "
                      f"runs over {pages} pages rather than using tiny text.")
    return (
        "Your study sheet is ready!\n\n"
        "Click the button below to download your PDF."
        f"{pages_note}\n\n"
        "Please download and save it to your device. Generated study sheets are only "
        f"available for {period} and are then deleted automatically. They are not stored "
        "permanently in LearnerTutors."
    )


def render_failed_message() -> str:
    """Reply when the PDF could not be produced."""
    return ("Sorry, I couldn't create the study sheet PDF this time. "
            "Please try your /notes request again.")
