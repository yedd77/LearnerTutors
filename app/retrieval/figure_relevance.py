"""Choose the document figures an answer may show: candidates, a cascade of judges, approval.

Candidates (never more than ``rag_figure_candidates``), each with its own identity:

- image search: the image index (vector_store.search_images: dense + keyword
  over the image's vision analysis, caption, heading and nearby text) with the
  same course/retrieval/visibility filter as text retrieval, scored on its own;
- page candidates: images on the same page/section as a retrieved passage
  (document_images.page_candidates; a different heading never matches).

Decorative images are never candidates. Each candidate then goes through a
cascade that spends an API call only when the cheaper stage cannot decide:

1. **Local pre-filter** (no API call, ``prefilter``): drops only obvious
   mismatches: an image-index hit farther than ``rag_figure_prefilter_distance_factor``
   times the relevance distance threshold that shares no word with the
   question, and a page candidate from a low-ranked passage that shares no
   word with the question although the image is well described. Everything
   uncertain continues.
2. **Text judge** (the chat model, from the stored vision analysis, caption,
   heading, page and nearby text): a clear match (relevant direct illustration
   or supporting evidence, confidence at least ``rag_figure_clear_confidence``)
   or a clear mismatch (unrelated/contextual at ``rag_figure_min_confidence`` or
   more) is final.
3. **Vision judge** (the vision model looks at the stored image with the
   question and its context), only when the stored analysis is missing or not
   usable (so stage 2 cannot judge) or the text judge is ambiguous. Without a
   vision model, an ambiguous text verdict is decided by the normal rule.

The verdict is structured: ``relevant``, ``relationship`` (direct_illustration,
supporting_evidence, contextual, unrelated, uncertain), ``reason`` and
``confidence``. Only relevant direct illustrations or supporting evidence with
at least ``rag_figure_min_confidence`` are approved, at most
MAX_PLACED_PER_ANSWER, direct illustrations and higher confidence first. Any
failure rejects that figure (fail closed).

Cache: the final verdict is kept for ``rag_figure_cache_hours`` (at most 12) per
course + student + chat session (``session_id`` of the chat request; without
one nothing is cached), image version, normalised question, figure context and
judge configuration (models, prompts, thresholds). Another session, student,
course, image version, context or configuration never reuses it, and similar
questions are not matched.

Counters (``metrics_snapshot``, also logged per request as ``chat.figures.stats``)
show how many candidates each stage saw and how many calls it made. Every
candidate is logged (``chat.figure.candidate``); reasons only at DEBUG. The
question text is never logged.
"""
import asyncio
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import hashlib
import logging
import re
import threading
import time
from typing import Literal

from pydantic import BaseModel, ValidationError, field_validator

from app.config import get_settings
from app.prompts.prompt_builder import _fill, _read_prompt
from app.prompts.prompt_registry import PROMPT_DIR
from app.providers import api_usage, llm_provider
from app.ingestion import document_images, image_descriptions
from app.retrieval import keyword_index, vector_store

logger = logging.getLogger("app.api.chat")
GRAPH_PROMPTS = PROMPT_DIR / "graph"
APPROVED = ("direct_illustration", "supporting_evidence")
CONTEXT_CHARS = 300
MAX_CACHE_HOURS = 12.0
PREFILTER_TOP_PASSAGES = 2     # page candidates from passages ranked below this need a word overlap
_CACHE_SIZE = 2048


class FigureJudgement(BaseModel):
    """Per-image relevance verdict."""
    relevant: bool = False
    relationship: Literal["direct_illustration", "supporting_evidence", "contextual",
                          "unrelated", "uncertain"] = "uncertain"
    reason: str = ""
    confidence: float = 0.0
    description: str = ""          # vision judge only: what it saw (used to describe the figure)

    @field_validator("relationship", mode="before")
    @classmethod
    def _relationship(cls, value):
        value = str(value or "").strip().lower().replace(" ", "_")
        return value if value in ("direct_illustration", "supporting_evidence", "contextual",
                                  "unrelated", "uncertain") else "uncertain"

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, number / 100 if number > 1 else number))

    @field_validator("reason", "description", mode="before")
    @classmethod
    def _text(cls, value):
        return image_descriptions._clean(str(value or ""), 600)


def approved(judgement: FigureJudgement, min_confidence: float) -> bool:
    return (judgement.relevant and judgement.relationship in APPROVED
            and judgement.confidence >= min_confidence)


# --------------------------------------------------------------------------- metrics
_metrics: Counter = Counter()
_metrics_lock = threading.Lock()


def metrics_snapshot() -> dict[str, int]:
    """Process-wide counters since start (no content, no identifiers)."""
    with _metrics_lock:
        return dict(_metrics)


def reset_metrics() -> None:
    with _metrics_lock:
        _metrics.clear()


@dataclass
class Tally:
    """Counts of one request, mirrored into the process-wide counters."""
    counts: Counter = field(default_factory=Counter)

    def add(self, name: str, n: int = 1) -> None:
        self.counts[name] += n
        with _metrics_lock:
            _metrics[name] += n


# --------------------------------------------------------------------------- cache
_cache: "OrderedDict[str, tuple[float, FigureJudgement, str]]" = OrderedDict()
_cache_lock = threading.Lock()


def cache_ttl_seconds() -> float:
    hours = min(get_settings().rag_figure_cache_hours, MAX_CACHE_HOURS)
    return max(0.0, hours) * 3600


def normalise_question(question: str) -> str:
    """Lower-cased words only, so spacing, case and punctuation do not matter (wording does)."""
    return " ".join(re.sub(r"[^\w\s]", " ", (question or "").lower()).split())


def _config_fingerprint(selection) -> str:
    """Everything about the judges that can change a verdict: models, prompts, thresholds."""
    settings = get_settings()
    prompts = "".join(_read_prompt(str(GRAPH_PROMPTS / name)) for name in
                      ("figure_relevance.md", "figure_relevance_vision.md"))
    parts = [prompts, image_descriptions.vision_id(selection), str(settings.rag_figure_min_confidence),
             str(settings.rag_figure_clear_confidence)]
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:16]


def _cache_key(scope: tuple, candidate: dict, question: str, fingerprint: str) -> str:
    entry = candidate["entry"]
    context = hashlib.sha256(
        f"{candidate['image_id']}\x00{entry.get('vision')}\x00{figure_text(entry)}".encode()).hexdigest()
    parts = [*map(str, scope), normalise_question(question), context, fingerprint]
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def _cached(key: str) -> tuple[FigureJudgement, str] | None:
    ttl = cache_ttl_seconds()
    with _cache_lock:
        item = _cache.get(key)
        if item is None or time.monotonic() - item[0] > ttl:
            _cache.pop(key, None)
            return None
        _cache.move_to_end(key)
        return item[1], item[2]


def _remember(key: str, judgement: FigureJudgement, stage: str) -> None:
    with _cache_lock:
        _cache[key] = (time.monotonic(), judgement, stage)
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


# --------------------------------------------------------------------------- candidates
def _distance_limit() -> float:
    settings = get_settings()
    value = settings.rag_figure_max_distance
    if value == 0:
        return settings.resolved_retrieval_max_distance
    return max(0.0, value)


def gather_candidates(queries: list[str], matches: list[dict], course_id: int,
                      include_course_documents: bool, limit: int,
                      tally: Tally | None = None) -> list[dict]:
    """Image-search hits and page candidates, deduplicated, decorative ones removed.

    Each candidate: ``image_id``, ``document_id``, ``filename``, ``entry``
    (manifest entry), ``sources`` (``search:..``, ``page``), ``score``,
    ``distance`` (image search only) and ``passage`` (page candidates: rank of
    the passage that led to it). The distance threshold is not applied here;
    ``prefilter`` decides.
    """
    if limit <= 0:
        return []
    found: dict[str, dict] = {}
    try:
        hits = vector_store.search_images(queries, course_id, include_course_documents, limit)
    except Exception as exc:              # the image index is optional; text answers go on
        logger.warning("chat.figures.search_failed error=%s", type(exc).__name__)
        hits = []
    for hit in hits:
        entry = document_images.entry_for(course_id, hit["document_id"], hit["image_id"])
        if entry is None or not document_images.usable(entry):
            continue                      # discarded/pending figures never compete (stale record)
        found[hit["image_id"]] = {
            "image_id": hit["image_id"], "document_id": hit["document_id"],
            "filename": str(hit["metadata"].get("filename", "")), "entry": entry,
            "sources": ["search:" + "+".join(hit["methods"])], "score": round(hit["score"], 4),
            "distance": None if hit["distance"] is None else round(hit["distance"], 4),
            "methods": hit["methods"], "passage": None,
        }
    for candidate in document_images.page_candidates(matches, course_id):
        existing = found.get(candidate["image_id"])
        if existing is not None:
            existing["sources"].append("page")
            existing["passage"] = candidate.get("passage")
            continue
        found[candidate["image_id"]] = {**candidate, "sources": ["page"], "score": None,
                                        "distance": None, "methods": []}
    decorative = [c for c in found.values() if c["entry"].get("classification") == "decorative"]
    candidates = [c for c in found.values() if c["entry"].get("classification") != "decorative"]
    if tally is not None:
        tally.add("figure_candidates", len(found))
        tally.add("stage1_rejected", len(decorative))
        tally.add("stage1_rejected_decorative", len(decorative))
    # Both sources first, then search hits by score, then page candidates in passage order.
    candidates.sort(key=lambda c: (-len(c["sources"]), c["score"] is None, -(c["score"] or 0)))
    return candidates[:limit]


# --------------------------------------------------------------------------- stage 1
def _own_text(entry: dict) -> str:
    return " ".join(str(entry.get(f) or "") for f in (
        "caption", "generated_caption", "description", "main_subject", "visible_text", "relationships",
        "educational_purpose", "heading", "text_before", "text_after"))


def prefilter(question: str, candidate: dict) -> str | None:
    """A reason code when the candidate is an obvious mismatch (no API call), else None.

    Deliberately narrow, because lexical overlap alone misses synonyms:

    - ``far_semantic_match``: an image-index hit beyond
      ``rag_figure_prefilter_distance_factor`` times the distance threshold, with no
      keyword hit and no word shared with the question (needs a calibrated threshold);
    - ``unlinked_low_ranked_page``: a page candidate from a passage ranked below
      ``PREFILTER_TOP_PASSAGES`` that shares no word with the question although the
      image is well described, so its content is known.
    """
    entry = candidate["entry"]
    terms = set(keyword_index.tokenize(question))
    if not terms or terms & set(keyword_index.tokenize(_own_text(entry))):
        return None
    if "keyword" in candidate.get("methods", []):
        return None
    factor = get_settings().rag_figure_prefilter_distance_factor
    threshold = _distance_limit()
    distance = candidate.get("distance")
    if (candidate.get("score") is not None and factor > 0 and threshold > 0
            and distance is not None and distance > threshold * factor):
        return "far_semantic_match"
    page_only = candidate.get("score") is None
    rank = candidate.get("passage")
    if page_only and _well_described(entry) and rank is not None and rank >= PREFILTER_TOP_PASSAGES:
        return "unlinked_low_ranked_page"
    return None


# --------------------------------------------------------------------------- judging
def figure_text(entry: dict) -> str:
    """What the judge (and the answer model) is told about one figure."""
    clean = image_descriptions._clean
    lines = []
    if entry.get("page"):
        lines.append(f"Page/slide: {entry['page']}")
    if entry.get("heading"):
        lines.append(f"Heading: {clean(entry['heading'], 200)}")
    if entry.get("caption") and document_images.has_genuine_caption(entry):
        lines.append(f"Original caption: {clean(entry['caption'], 300)}")
    if entry.get("generated_caption"):
        lines.append(f"Generated caption (from the vision analysis): {clean(entry['generated_caption'], 300)}")
    if entry.get("image_type"):
        lines.append(f"Type: {entry['image_type']}")
    if entry.get("description"):
        lines.append(f"Shows (observed): {clean(entry['description'], 1500)}")
    if entry.get("visible_text"):
        lines.append(f"Text in the image: {clean(entry['visible_text'], 600)}")
    if entry.get("relationships"):
        lines.append(f"Relationships shown: {clean(entry['relationships'], 400)}")
    if entry.get("interpretation"):
        lines.append(f"Likely meaning (inferred): {clean(entry['interpretation'], 400)}")
    lines.append(f"Text before: {clean(entry.get('text_before') or '', CONTEXT_CHARS) or '(none)'}")
    lines.append(f"Text after: {clean(entry.get('text_after') or '', CONTEXT_CHARS) or '(none)'}")
    return "\n".join(lines)


def _passage_for(candidate: dict, entry: dict, matches: list[dict]) -> int | None:
    """The [Sn] passage a figure belongs with: the passage it was found in, else the
    first passage from the same document page. None when no passage is on its page."""
    if isinstance(candidate.get("passage"), int):
        return candidate["passage"] + 1
    for number, match in enumerate(matches, 1):
        metadata = match.get("metadata", {})
        if (str(metadata.get("document_id", "")) == str(candidate["document_id"])
                and entry.get("page") and metadata.get("page") == entry.get("page")):
            return number
    return None


def _well_described(entry: dict) -> bool:
    return (entry.get("vision_status") == "ok" and bool(entry.get("description"))
            and entry.get("classification") != "uncertain")


async def _judge_text(question: str, entry: dict, provider, model, fallback) -> FigureJudgement:
    prompt = _fill(_read_prompt(str(GRAPH_PROMPTS / "figure_relevance.md")),
                   question=question, figure=figure_text(entry))
    messages = [{"role": "system", "content": "You are a precise relevance judge. Return only valid JSON."},
                {"role": "user", "content": prompt}]
    with api_usage.operation("figure_text_judge"):
        return await llm_provider.generate_structured(
            messages, FigureJudgement, provider, model,
            timeout=get_settings().rag_aux_timeout_seconds, fallback=fallback)


def _judge_vision(question: str, entry: dict, png: bytes, selection: tuple[str, str]) -> FigureJudgement:
    prompt = _fill(_read_prompt(str(GRAPH_PROMPTS / "figure_relevance_vision.md")),
                   question=question, figure=figure_text(entry))
    settings = get_settings()
    for attempt in range(2):
        with api_usage.operation("figure_vision_judge"), api_usage.maybe_retry(attempt):
            text = image_descriptions.call_with_retries(
                lambda: llm_provider.describe_image(png, prompt, *selection, json_mode=True),
                min(1, max(0, settings.vision_retries)), "chat.figure.vision")
        try:
            return image_descriptions.parse_json(text, FigureJudgement)
        except (ValueError, ValidationError):
            if attempt:
                raise llm_provider.ProviderError("vision judge returned malformed output",
                                                 cause="07", subsystem="02")
            prompt += "\n\nReply with the JSON object only."
    raise AssertionError("unreachable")


def text_decision(verdict: FigureJudgement) -> Literal["approve", "reject", "escalate"]:
    """Is a text verdict final? Clear match: approve. Clear mismatch: reject. Else escalate."""
    settings = get_settings()
    if approved(verdict, settings.rag_figure_clear_confidence):
        return "approve"
    if (not verdict.relevant and verdict.relationship in ("unrelated", "contextual")
            and verdict.confidence >= settings.rag_figure_min_confidence):
        return "reject"
    return "escalate"


@dataclass
class JudgeContext:
    """What the cascade needs besides the question and the candidate."""
    course_id: int
    provider: str | None
    model: str | None
    fallback: tuple[str, str] | None
    scope: tuple | None = None            # (course, student, session) cache scope; None = no cache
    tally: Tally = field(default_factory=Tally)


async def judge(question: str, candidate: dict, ctx: JudgeContext) -> tuple[FigureJudgement | None, str, int]:
    """Run stages 2-3 for one candidate: ``(verdict or None on failure, stage label, provider calls)``.

    Stage labels: ``cache``, ``text``, ``vision`` (no usable analysis, or no text
    judge possible), ``text+vision`` (escalated), ``text-undecided`` (ambiguous,
    no vision model), ``failed``.
    """
    entry = candidate["entry"]
    selection = image_descriptions.vision_selection()
    settings = get_settings()
    key = None
    if ctx.scope is not None and cache_ttl_seconds() > 0:
        key = _cache_key((*ctx.scope, ctx.provider, ctx.model), candidate, question,
                         _config_fingerprint(selection))
        hit = _cached(key)
        if hit is not None:
            api_usage.note("relevance_cache_hits")
            ctx.tally.add("cache_hits")
            return hit[0], "cache", 0
        ctx.tally.add("cache_misses")

    calls = 0
    verdict: FigureJudgement | None = None
    stage = "text"
    escalate = not _well_described(entry) and selection is not None      # stage 2 cannot judge it
    if not escalate:
        ctx.tally.add("stage2_calls")
        calls += 1
        try:
            verdict = await _judge_text(question, entry, ctx.provider, ctx.model, ctx.fallback)
        except Exception as exc:  # fail closed for this figure; CancelledError is not an Exception
            logger.warning("chat.figure.judge_failed image=%s judge=text error=%s",
                           candidate["image_id"], type(exc).__name__)
            ctx.tally.add("stage2_failed")
            return None, "failed", calls
        decision = text_decision(verdict)
        ctx.tally.add({"approve": "stage2_approved", "reject": "stage2_rejected",
                       "escalate": "stage2_escalated"}[decision])
        escalate = decision == "escalate" and selection is not None
        if decision == "escalate" and selection is None:
            stage = "text-undecided"
    if escalate:
        png = document_images.stored_png(ctx.course_id, candidate["document_id"], candidate["image_id"])
        if png:
            stage = "text+vision" if verdict is not None else "vision"
            ctx.tally.add("stage3_calls")
            calls += 1
            try:
                verdict = await asyncio.wait_for(
                    asyncio.to_thread(_judge_vision, question, entry, png, selection),
                    timeout=max(settings.rag_aux_timeout_seconds * 2, 10))
            except Exception as exc:
                logger.warning("chat.figure.judge_failed image=%s judge=vision error=%s",
                               candidate["image_id"], type(exc).__name__)
                ctx.tally.add("stage3_failed")
                return None, "failed", calls
            ctx.tally.add("stage3_approved" if approved(verdict, settings.rag_figure_min_confidence)
                          else "stage3_rejected")
        elif verdict is None:
            return None, "failed", calls          # nothing to judge from
    if key is not None and verdict is not None:
        _remember(key, verdict, stage)
    return verdict, stage, calls


async def select_figures(question: str, queries: list[str], matches: list[dict], course_id: int,
                         include_course_documents: bool, provider, model, fallback,
                         request_id: str = "", user_id: int | None = None,
                         session_id: str | None = None) -> tuple[list[dict], int]:
    """Approved figures as answer images (``IMG1..``) and the number of provider calls made.

    Image dicts: ``marker``, ``image_id``, ``document_id``, ``filename``,
    ``page``, ``caption``, ``description``, ``heading``, ``relationship``.
    ``session_id`` (with ``user_id``) scopes the verdict cache; without it
    every request judges afresh.
    """
    settings = get_settings()
    if not settings.rag_figure_check or not include_course_documents:
        return [], 0
    tally = Tally()
    candidates = await asyncio.to_thread(gather_candidates, queries or [question], matches, course_id,
                                         include_course_documents, max(0, settings.rag_figure_candidates),
                                         tally)
    survivors = []
    for candidate in candidates:
        reason = prefilter(question, candidate)
        if reason:
            tally.add("stage1_rejected")
            tally.add(f"stage1_rejected_{reason}")
            candidate["verdict"], candidate["judge"], candidate["prefilter"] = None, "stage1", reason
        else:
            tally.add("stage1_passed")
            survivors.append(candidate)
    if candidates:
        scope = None
        if session_id and user_id:
            scope = (int(course_id), int(user_id), str(session_id)[:100])
        jctx = JudgeContext(course_id=course_id, provider=provider, model=model, fallback=fallback,
                            scope=scope, tally=tally)
        semaphore = asyncio.Semaphore(max(1, settings.rag_figure_concurrency))

        async def run(candidate):
            async with semaphore:
                return await judge(question, candidate, jctx)

        verdicts = await asyncio.gather(*(run(c) for c in survivors))
    else:
        verdicts = []
    calls = sum(v[2] for v in verdicts)
    accepted = []
    for candidate, (verdict, kind, _) in zip(survivors, verdicts):
        ok = verdict is not None and approved(verdict, settings.rag_figure_min_confidence)
        if ok:
            accepted.append((candidate, verdict))
        candidate["verdict"], candidate["judge"] = verdict, kind
    accepted.sort(key=lambda item: (item[1].relationship != "direct_illustration", -item[1].confidence))
    included = {c["image_id"] for c, _ in accepted[:document_images.MAX_PLACED_PER_ANSWER]}
    for candidate in candidates:
        verdict = candidate["verdict"]
        logger.info(
            "chat.figure.candidate id=%s image=%s document=%s page=%s sources=%s score=%s distance=%s "
            "classification=%s stage=%s relevant=%s relationship=%s confidence=%s included=%s",
            request_id, candidate["image_id"], candidate["document_id"], candidate["entry"].get("page"),
            ",".join(candidate["sources"]), candidate["score"], candidate["distance"],
            candidate["entry"].get("classification", "-"),
            candidate.get("prefilter") and f"stage1:{candidate['prefilter']}" or candidate["judge"],
            None if verdict is None else verdict.relevant,
            "none" if verdict is None else verdict.relationship,
            None if verdict is None else round(verdict.confidence, 2),
            candidate["image_id"] in included)
        if verdict is not None:
            logger.debug("chat.figure.reason id=%s image=%s reason=%s", request_id,
                         candidate["image_id"], verdict.reason)
    if tally.counts:
        logger.info("chat.figures.stats id=%s %s", request_id,
                    " ".join(f"{k}={v}" for k, v in sorted(tally.counts.items())))
    images = []
    for candidate, verdict in accepted[:document_images.MAX_PLACED_PER_ANSWER]:
        entry = candidate["entry"]
        description = entry.get("description") or verdict.description
        images.append({
            "marker": f"IMG{len(images) + 1}", "image_id": candidate["image_id"],
            "document_id": candidate["document_id"], "filename": candidate["filename"],
            "page": entry.get("page"), "caption": document_images.label({**entry, "description": description}),
            "description": description, "heading": entry.get("heading"),
            "visible_text": entry.get("visible_text"), "relationship": verdict.relationship,
            # Prompt-only fields (not returned to the client): where the figure fits.
            "original_caption": entry.get("caption") if document_images.has_genuine_caption(entry) else "",
            "generated_caption": entry.get("generated_caption") or "",
            "passage": _passage_for(candidate, entry, matches),
            "reason": verdict.reason,
        })
    tally.add("figures_approved", len(images))
    return images, calls
