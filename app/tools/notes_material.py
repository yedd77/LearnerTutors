"""/notes material: which course documents to read, merged with vector hits, batched.

The study sheet is written from two sources, both read through the vector
store's course/retrieval/visibility filter for the request's course only:

1. Documents or sections picked from the course's own document list (file
   names and headings) by one LLM call (``select_documents``). Names are only
   clues: the model sees every searchable document of the course, and it can
   only pick from that list, so it never widens access. A broad request reads
   whole documents; a focused one reads the matching sections.
2. The usual hybrid vector/keyword hits (already graded and refined), which
   also covers documents with uninformative names.

``gather`` merges both at chunk level, drops duplicates and returns passages
in course order: documents by file name (numbers compared as numbers), chunks
by position, one passage per page and heading. The total is capped at
``notes_batch_chars * notes_max_batches``; vector hits are kept first, so a
cut drops the end of a broad document rather than the most relevant text.
``batches`` splits the passages for the model without splitting a passage.

``select_figures`` offers figures without any LLM call: images found by image
search or sitting on a gathered page, kept when their vector is close to a
gathered chunk and attached to the nearest passage.
"""
import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.prompts.prompt_builder import CORE_DIR, _fill, _read_prompt
from app.prompts.prompt_registry import PROMPT_DIR
from app.providers import llm_provider
from app.ingestion import document_images
from app.retrieval import figure_relevance, retrieval, vector_store

logger = logging.getLogger(__name__)

PLAN_PROMPT = PROMPT_DIR / "graph" / "notes_plan.md"
MAX_HEADINGS_PER_DOCUMENT = 40
MAX_PASSAGE_CHARS = 4000          # one page/section passage; keeps batches evenly filled
Scope = Literal["broad", "focused"]


class PlanDocument(BaseModel):
    """One document picked from the list: its reference and, optionally, sections."""
    ref: str = Field(min_length=1, max_length=12)
    headings: list[str] = Field(default_factory=list, max_length=MAX_HEADINGS_PER_DOCUMENT)


class NotesPlan(BaseModel):
    """The model's reading of the request: broad or focused, and what to read."""
    scope: Scope
    documents: list[PlanDocument] = Field(default_factory=list, max_length=20)


@dataclass(frozen=True)
class Selection:
    """A document to read: whole (no headings) or only the listed sections."""
    document_id: str
    headings: tuple[str, ...] = ()


# --------------------------------------------------------------------------- selection
def catalogue_text(documents: list[dict], max_chars: int) -> tuple[str, dict[str, dict]]:
    """The document list shown to the model, and its references (``D1``...) to documents.

    File names and headings are document text, so they are put on one line
    each without brackets. Documents that no longer fit in ``max_chars`` are
    listed without sections, then left out.
    """
    lines: list[str] = []
    refs: dict[str, dict] = {}
    used = 0
    for number, document in enumerate(documents, 1):
        ref = f"D{number}"
        name = retrieval._clean_line(document.get("filename") or "Untitled document", 200)
        head = f"[{ref}] {name} ({document.get('chunks', 0)} chunks)"
        headings = [retrieval._clean_line(h, 120) for h in document.get("headings", [])]
        shown = headings[:MAX_HEADINGS_PER_DOCUMENT]
        line = head
        if shown:
            line += "\n    sections: " + " | ".join(shown)
            if len(headings) > len(shown):
                line += f" | ... and {len(headings) - len(shown)} more"
        if used + len(line) + 1 > max_chars:
            line = head
            if used + len(line) + 1 > max_chars:
                break
        lines.append(line)
        refs[ref] = document
        used += len(line) + 1
    return "\n".join(lines), refs


def resolve_plan(plan: NotesPlan, refs: dict[str, dict], max_documents: int) -> list[Selection]:
    """Turn the model's picks into selections; unknown references and headings are dropped.

    A heading must match one of that document's headings (ignoring case and
    spacing). A document picked with headings of which none match is read
    whole only for a broad request.
    """
    selections: list[Selection] = []
    seen: set[str] = set()
    for pick in plan.documents:
        document = refs.get(pick.ref.strip().strip("[]").upper())
        if document is None or document["document_id"] in seen:
            continue
        known = {" ".join(h.split()).casefold(): h for h in document.get("headings", [])}
        headings = tuple(dict.fromkeys(known[key] for key in
                                       (" ".join(h.split()).casefold() for h in pick.headings)
                                       if key in known))
        if pick.headings and not headings and plan.scope == "focused":
            continue
        if plan.scope == "broad":
            headings = ()                   # broad requests read whole documents
        seen.add(document["document_id"])
        selections.append(Selection(document["document_id"], headings))
        if len(selections) >= max(0, max_documents):
            break
    return selections


def plan_messages(question: str, catalogue: str, history: str) -> list[dict[str, str]]:
    """Messages for the document-selection call."""
    system = ("You are a precise selection component for a course study-sheet tool. "
              "Return only valid JSON.")
    prompt = _fill(_read_prompt(str(PLAN_PROMPT)), catalogue=catalogue, history=history,
                   question=question)
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


async def select_documents(question: str, history: list[dict], documents: list[dict],
                           provider: str, model: str, fallback: tuple[str, str] | None = None,
                           settings: Settings | None = None,
                           request_id: str = "") -> tuple[Scope, list[Selection], int]:
    """Ask the model which of the course's documents fit the request.

    Returns ``(scope, selections, llm_calls)``. Fails open: with no documents,
    selection switched off or a failed call, there are no selections and the
    sheet is written from the vector hits alone.
    """
    settings = settings or get_settings()
    if not documents or not settings.notes_document_selection:
        return "focused", [], 0
    catalogue, refs = catalogue_text(documents, max(500, settings.notes_catalogue_chars))
    try:
        plan = await llm_provider.generate_structured(
            plan_messages(question, catalogue, llm_provider._history_text(history)),
            NotesPlan, provider, model, timeout=settings.rag_aux_timeout_seconds,
            fallback=fallback,
        )
    except Exception as exc:  # fail open; CancelledError is not an Exception
        logger.warning("notes.select.fallback id=%s error=%s", request_id, type(exc).__name__)
        return "focused", [], 1
    selections = resolve_plan(plan, refs, settings.notes_max_documents)
    logger.info("notes.select.done id=%s scope=%s listed=%s picked=%s kept=%s sections=%s",
                request_id, plan.scope, len(refs), len(plan.documents), len(selections),
                sum(len(s.headings) for s in selections))
    return plan.scope, selections, 1


# --------------------------------------------------------------------------- gathering
def _index(row: dict) -> int | None:
    value = row.get("metadata", {}).get("chunk_index")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _hit_chunks(matches: list[dict], course_id: int) -> tuple[list[dict], list[dict]]:
    """The chunks behind refined vector passages (merged passages re-read per chunk).

    Returns ``(positioned, legacy)``: rows with a chunk position, in hit order,
    and legacy rows (indexed before positions existed) as they are.
    """
    positioned: list[dict] = []
    legacy: list[dict] = []
    wanted: dict[str, list[int]] = {}
    for match in matches:
        span = match.get("chunk_range")
        if span and span[1] > span[0]:
            document_id = str(match["metadata"].get("document_id"))
            wanted.setdefault(document_id, []).extend(range(span[0], span[1] + 1))
        elif _index(match) is not None:
            positioned.append({"chunk_id": match["chunk_id"], "text": match["text"],
                               "metadata": match["metadata"]})
        else:
            legacy.append(match)
    fetched: dict[tuple[str, int], dict] = {}
    for document_id, indexes in wanted.items():
        for row in vector_store.document_chunks_at(document_id, course_id, indexes):
            fetched[(document_id, _index(row))] = row
    rows: list[dict] = []
    for match in matches:                  # keep hit order (best first)
        span = match.get("chunk_range")
        if span and span[1] > span[0]:
            document_id = str(match["metadata"].get("document_id"))
            rows += [fetched[(document_id, i)] for i in range(span[0], span[1] + 1)
                     if (document_id, i) in fetched]
        elif _index(match) is not None:
            rows.append(next(r for r in positioned if r["chunk_id"] == match["chunk_id"]))
    return rows, legacy


def gather(matches: list[dict], selections: list[Selection], scope: Scope, course_id: int,
           documents: list[dict], settings: Settings | None = None,
           request_id: str = "") -> list[dict]:
    """Merge vector hits with the selected documents/sections into ordered passages.

    Every read uses the vector store's access filter for ``course_id``. A
    focused request reads a whole document (one picked without sections) only
    when it fits in one batch; a broad one reads whole documents up to the cap.
    """
    settings = settings or get_settings()
    batch_chars = max(1000, settings.notes_batch_chars)
    budget = batch_chars * max(1, settings.notes_max_batches)
    chosen: dict[tuple[str, int], dict] = {}
    used = 0
    truncated = 0

    def add(row: dict) -> None:
        nonlocal used, truncated
        key = (str(row["metadata"].get("document_id")), _index(row))
        if key in chosen:
            return
        if used + len(row["text"]) > budget:
            truncated += 1
            return
        chosen[key] = row
        used += len(row["text"])

    hit_rows, legacy = _hit_chunks(matches, course_id)
    for row in hit_rows:
        add(row)
    sizes = {d["document_id"]: d.get("chars", 0) for d in documents}
    for selection in selections:
        if selection.headings:
            for heading in selection.headings:
                for row in vector_store.ordered_document_chunks(selection.document_id, course_id,
                                                                heading):
                    add(row)
        elif scope == "broad" or sizes.get(selection.document_id, budget) <= batch_chars:
            for row in vector_store.ordered_document_chunks(selection.document_id, course_id):
                add(row)

    position = {d["document_id"]: i for i, d in enumerate(documents)}
    first_hit: dict[str, int] = {}
    for rank, match in enumerate(matches):
        first_hit.setdefault(str(match["metadata"].get("document_id")), rank)

    def document_key(document_id: str) -> tuple:
        return (position.get(document_id, len(position)), first_hit.get(document_id, 0), document_id)

    rows = sorted(chosen.values(), key=lambda r: (document_key(str(r["metadata"].get("document_id"))),
                                                  _index(r)))
    passages = retrieval.page_passages(rows, split_headings=True, max_chars=MAX_PASSAGE_CHARS)
    kept_legacy = []
    for match in legacy:                   # chunks indexed before positions existed
        if used + len(match["text"]) <= budget:
            kept_legacy.append(match)
            used += len(match["text"])
    legacy = kept_legacy
    passages += [{**m, "chunk_count": int(m.get("chunk_count", 1)), "chunk_ids": [m["chunk_id"]]}
                 for m in legacy]
    logger.info("notes.gather.done id=%s scope=%s hits=%s selected=%s chunks=%s passages=%s "
                "chars=%s truncated_chunks=%s", request_id, scope, len(matches), len(selections),
                len(chosen) + len(legacy), len(passages), used, truncated)
    return passages


def batches(passages: list[dict], max_chars: int) -> list[list[dict]]:
    """Consecutive groups of passages of at most ``max_chars`` (a longer passage stands alone)."""
    groups: list[list[dict]] = []
    size = 0
    for passage in passages:
        length = len(passage["text"])
        if groups and size + length <= max_chars:
            groups[-1].append(passage)
            size += length
        else:
            groups.append([passage])
            size = length
    return groups


# --------------------------------------------------------------------------- figures
def _figure_limit(settings: Settings) -> float | None:
    """Largest cosine distance a figure may have to a gathered chunk; None = no limit."""
    if settings.notes_figure_max_distance > 0:
        return settings.notes_figure_max_distance
    if settings.notes_figure_max_distance < 0:
        return None
    threshold = settings.resolved_retrieval_max_distance
    return threshold if threshold > 0 else None


def select_figures(passages: list[dict], queries: list[str], course_id: int,
                   include_course_documents: bool, settings: Settings | None = None,
                   request_id: str = "") -> list[dict]:
    """Figures close (by vector) to the gathered text, each tied to its nearest passage.

    Candidates come from ``figure_relevance.gather_candidates`` (image search
    plus images on a gathered page/section; decorative and unusable ones never
    appear). Each is kept when its image-record vector is within the limit of
    some gathered chunk's vector. Returns at most ``notes_max_figures`` entries
    in passage order, marked ``IMG1``..; ``passage`` is the passage's position.
    Any failure means no figures, never a failed sheet.
    """
    settings = settings or get_settings()
    limit = max(0, settings.notes_max_figures)
    if not limit or not passages:
        return []
    try:
        candidates = figure_relevance.gather_candidates(queries, passages, course_id,
                                                        include_course_documents, min(30, limit * 3))
        if not candidates:
            return []
        images = vector_store.image_embeddings(course_id, [c["image_id"] for c in candidates])
        chunk_ids = [chunk_id for p in passages for chunk_id in p.get("chunk_ids", [p["chunk_id"]])]
        chunks = vector_store.chunk_embeddings(course_id, chunk_ids)
    except Exception as exc:
        logger.warning("notes.figures.failed id=%s error=%s", request_id, type(exc).__name__)
        return []
    max_distance = _figure_limit(settings)
    scored = []
    for candidate in candidates:
        vector = images.get(candidate["image_id"])
        if vector is None:
            continue
        best = None
        for position, passage in enumerate(passages):
            for chunk_id in passage.get("chunk_ids", [passage["chunk_id"]]):
                if chunk_id in chunks:
                    distance = vector_store._cosine_distance(vector, chunks[chunk_id])
                    if best is None or distance < best[0]:
                        best = (distance, position)
        if best is None or (max_distance is not None and best[0] > max_distance):
            continue
        scored.append((best[0], best[1], candidate))
    scored.sort(key=lambda item: item[0])
    kept = sorted(scored[:limit], key=lambda item: (item[1], item[0]))
    figures = []
    for number, (distance, position, candidate) in enumerate(kept, 1):
        entry = candidate["entry"]
        figures.append({
            "marker": f"IMG{number}", "image_id": candidate["image_id"],
            "document_id": candidate["document_id"], "filename": candidate.get("filename", ""),
            "page": entry.get("page"), "heading": entry.get("heading") or "",
            "passage": position, "distance": round(distance, 4),
            "original_caption": entry.get("caption") if document_images.has_genuine_caption(entry) else "",
            "generated_caption": entry.get("generated_caption") or "",
            "description": entry.get("description") or "",
            "visible_text": entry.get("visible_text") or "",
            "label": document_images.label(entry),
        })
    logger.info("notes.figures.done id=%s candidates=%s close=%s offered=%s max_distance=%s",
                request_id, len(candidates), len(scored), len(figures),
                "none" if max_distance is None else f"{max_distance:.3f}")
    return figures


def batch_context(batch: list[dict], start: int, figures: list[dict]) -> str:
    """Context for one batch: its passages as [S1..] and the figures that belong to them.

    ``start`` is the position of the batch's first passage among all passages.
    """
    local = []
    for figure in figures:
        offset = figure["passage"] - start
        if 0 <= offset < len(batch):
            local.append({**figure, "passage": offset + 1})
    context, _ = retrieval.build_context_and_sources(batch, local)
    return context
