"""Graph nodes. Every node reads the access scope from ``runtime.context`` only."""
import asyncio
import logging
import re
import time
from typing import Literal

from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.prompts.prompt_builder import _fill, _read_prompt
from app.prompts.prompt_registry import PROMPT_DIR
from app.rag_graph.context import RagContext
from app.rag_graph.state import RagState
from app.providers import api_usage, llm_provider
from app.ingestion import document_images
from app.retrieval import figure_relevance, retrieval, vector_store
from app.tools import exam_blueprint as blueprints
from app.tools import exam_paper as exams
from app.tools import flashcards as decks
from app.tools import notes_material
from app.tools import practice_quiz as quizzes
from app.tools import study_sheet as sheets

logger = logging.getLogger("app.rag_graph")
chat_logger = logging.getLogger("app.api.chat")  # keep the existing chat.* log events
GRAPH_PROMPTS = PROMPT_DIR / "graph"
MAX_ATTEMPTS_CAP = 3

CONVERSATIONAL_FALLBACK = (
    "Hi! I'm your course assistant. Ask me anything about your course materials, "
    "and I can also explain concepts, or make notes, flashcards and practice quizzes."
)


class Intent(BaseModel):
    """Classifier output schema."""
    intent: Literal["conversational", "course_question"]


class SearchQuery(BaseModel):
    """Query-rewrite output schema: the main query plus sub-queries for multi-part questions."""
    query: str = Field(min_length=1, max_length=500)
    sub_queries: list[str] = Field(default_factory=list)


class Ranking(BaseModel):
    """Rerank output schema: 1-based passage numbers, most useful first."""
    ranking: list[int] = Field(default_factory=list)


MAX_SUB_QUERIES = 2
RERANK_EXCERPT_CHARS = 600

# Two questions in one message: "..., and how does ...?", "...? What ...?"
_COMPOUND = re.compile(
    r"\b(?:and|also|as well as|plus)\s+(?:how|what|why|when|where|which|who|whether|does|do|is|are"
    r"|can|list|explain|describe|compare)\b|\?\s*\S.*\?",
    re.IGNORECASE,
)


def is_compound(question: str) -> bool:
    """True when a message likely asks about more than one thing."""
    return bool(_COMPOUND.search(question))


def max_attempts(settings: Settings) -> int:
    """RAG_MAX_RETRIEVAL_ATTEMPTS clamped to 1..MAX_ATTEMPTS_CAP."""
    return min(MAX_ATTEMPTS_CAP, max(1, settings.rag_max_retrieval_attempts))


def _aux_messages(prompt_file: str, **values: str) -> list[dict[str, str]]:
    """Build the messages for a classify/rewrite call from a prompt file in prompts/graph."""
    prompt = _fill(_read_prompt(str(GRAPH_PROMPTS / prompt_file)), **values)
    return [
        {"role": "system", "content": "You are a precise routing component. Return only valid JSON."},
        {"role": "user", "content": prompt},
    ]


# --------------------------------------------------------------------------- classify
_SOCIAL = (
    r"hi+|hello+|hey+|hiya|yo|greetings|good (?:morning|afternoon|evening|night|day)"
    r"|thanks|thank you|thank u|thx|ty|tq|cheers|much appreciated|appreciate it"
    r"|bye|goodbye|good bye|see you|see ya|later|ok|okay|k|cool|nice|great|awesome|perfect"
    r"|got it|understood|i see|alright|sure|noted"
    r"|who are you|what are you|what can you do|what do you do|how are you|how are you doing"
    r"|hows it going|whats up|sup|help|help me|can you help me|can you help"
)
_FILLER = r"(?: (?:there|so much|a lot|very much|again|bot|assistant|everyone|all|sir|miss|maam|mate|buddy))*"
_SOCIAL_ONLY = re.compile(rf"(?:(?:{_SOCIAL}){_FILLER})(?: (?:{_SOCIAL}){_FILLER})*")
_QUESTION_START = {
    "what", "why", "how", "when", "where", "which", "who", "whose", "whom", "is", "are", "was",
    "were", "does", "do", "did", "can", "could", "should", "would", "will", "explain", "describe",
    "define", "list", "compare", "contrast", "summarise", "summarize", "give", "tell", "show",
    "calculate", "solve", "find", "derive", "prove", "outline", "discuss", "identify", "state",
    "whats", "whys", "hows", "wheres", "whens", "whos", "isnt", "arent", "doesnt", "cant",
}


def heuristic_intent(message: str) -> str | None:
    """Cheap classification. None means ambiguous: ask the LLM."""
    normalised = " ".join(re.sub(r"[^\w\s]", " ", message.lower().replace("'", "")).split())
    if not normalised or _SOCIAL_ONLY.fullmatch(normalised):
        return "conversational"
    words = normalised.split()
    if message.rstrip().endswith("?") or words[0] in _QUESTION_START or len(words) >= 6:
        return "course_question"
    return None


async def classify(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Decide between a conversational reply and the course-question path.

    Explicit tools and slash commands always take the course path, then the
    regex heuristic decides clear cases, and only ambiguous messages use the
    LLM classifier. Any classifier failure falls back to the course path.
    """
    route = state["route"]
    if route.explicit_command or route.tool.id != "ask":
        return {"intent": "course_question", "classified_by": "router"}
    intent = heuristic_intent(state["question"])
    if intent is not None:
        return {"intent": intent, "classified_by": "heuristic"}

    ctx = runtime.context
    try:
        result = await llm_provider.generate_structured(
            _aux_messages("classify.md", history=llm_provider._history_text(state.get("history", [])),
                          question=state["question"]),
            Intent, ctx.provider, ctx.model, timeout=get_settings().rag_aux_timeout_seconds,
            fallback=ctx.fallback,
        )
        return {"intent": result.intent, "classified_by": "llm", "llm_calls": 1}
    except Exception as exc:  # fail open to the safe default; CancelledError is not an Exception
        logger.warning("rag_graph.classify.fallback id=%s error=%s", ctx.request_id, exc)
        return {"intent": "course_question", "classified_by": "fallback", "llm_calls": 1}


def after_classify(state: RagState) -> str:
    """Edge: conversational_reply or rewrite_query."""
    return "conversational_reply" if state["intent"] == "conversational" else "rewrite_query"


# --------------------------------------------------------------------------- conversational
async def conversational_reply(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Short friendly reply with no retrieval; a static reply is used if the LLM fails."""
    ctx = runtime.context
    messages = [{"role": "system", "content": _read_prompt(str(GRAPH_PROMPTS / "conversational.md"))}]
    messages += [
        {"role": item["role"], "content": str(item["content"])[:2000]}
        for item in state.get("history", [])[-6:]
        if item.get("role") in ("user", "assistant")
    ]
    messages.append({"role": "user", "content": state["question"]})
    try:
        answer = await llm_provider.generate_messages_async(messages, ctx.provider, ctx.model,
                                                            fallback=ctx.fallback)
    except Exception as exc:
        logger.warning("rag_graph.conversational.fallback id=%s error=%s", ctx.request_id, exc)
        answer = CONVERSATIONAL_FALLBACK
    return {"answer": answer, "matches": [], "sources": [], "context": "",
            "outcome": "conversational", "llm_calls": 1}


# --------------------------------------------------------------------------- course path
async def rewrite_query(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Choose the search text for this attempt.

    A simple first turn uses the question as-is. Follow-ups are condensed with
    the history, retries are reworded, and multi-part questions are split into
    up to 3 searches, all by the LLM. The result is used only for search,
    never for generation.
    """
    question = state["question"]
    attempts = state.get("attempts", 0)
    history = state.get("history", [])
    # Simple first turns need no rewrite.
    if attempts == 0 and not history and not is_compound(question):
        return {"search_query": question, "search_queries": [question], "next_step": "retrieve"}

    ctx = runtime.context
    retry_note = ""
    if attempts:
        retry_note = (
            "- An earlier search found nothing relevant. Use different wording: broader key "
            f"terms or likely textbook vocabulary. Earlier search: {state.get('search_query', '')[:300]}"
        )
    try:
        result = await llm_provider.generate_structured(
            _aux_messages("rewrite.md", retry_note=retry_note,
                          history=llm_provider._history_text(history), question=question),
            SearchQuery, ctx.provider, ctx.model, timeout=get_settings().rag_aux_timeout_seconds,
            fallback=ctx.fallback,
        )
        query = " ".join(result.query.split())[:500] or question
        sub_queries = [" ".join(q.split())[:500] for q in result.sub_queries if q and q.strip()]
    except Exception as exc:
        logger.warning("rag_graph.rewrite.fallback id=%s error=%s", ctx.request_id, exc)
        query, sub_queries = question, []
    queries = list(dict.fromkeys([query, *sub_queries[:MAX_SUB_QUERIES]]))
    # A retry with the same text would return the same chunks: stop instead.
    repeated = attempts > 0 and query.casefold() == state.get("search_query", "").casefold()
    next_step = "retrieve"
    if repeated:
        # /notes can still use the course's document list (see grade).
        notes = sheets.is_notes(state["route"].tool.id) and get_settings().notes_document_selection
        next_step = "refine" if notes else "no_context"
    return {"search_query": query, "search_queries": queries, "next_step": next_step,
            "llm_calls": 1}


def after_rewrite(state: RagState) -> str:
    """Edge: retrieve; no_context when a retry would repeat the same query (refine for /notes)."""
    return state["next_step"]


def final_top_k(state: RagState, settings: Settings) -> int:
    """Passages that reach the model: the tool's top_k, or the widened /notes and /quiz value."""
    if state.get("expanded"):
        # Approved wider /notes search or broader /quiz topic: more chunks, still only this course.
        return sheets.expanded_top_k(settings)
    return state["route"].tool.top_k or settings.top_k


async def retrieve(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Hybrid-search the course with the current queries; the scope comes only from runtime.context."""
    ctx = runtime.context
    settings = get_settings()
    top_k = final_top_k(state, settings)
    queries = state.get("search_queries") or [state["search_query"]]
    started = time.perf_counter()
    chat_logger.info("chat.retrieval.start id=%s course=%s top_k=%s queries=%s attempt=%s expanded=%s",
                     ctx.request_id, ctx.course_id, top_k, len(queries), state.get("attempts", 0) + 1,
                     bool(state.get("expanded")))
    loop = asyncio.get_running_loop()
    matches = await loop.run_in_executor(
        retrieval.get_retrieval_executor(),
        api_usage.bind(vector_store.hybrid_search),   # keeps the request's usage tracker
        queries,                        # the only model-influenced argument
        ctx.course_id,
        ctx.include_course_documents,
        top_k,
    )
    chat_logger.info("chat.retrieval.finish id=%s chunks=%s duration_ms=%.2f",
                     ctx.request_id, len(matches), (time.perf_counter() - started) * 1000)
    matches = retrieval.enabled_only(matches)
    return {"matches": matches, "retrieved_raw": len(matches),
            "attempts": state.get("attempts", 0) + 1}


def grade_matches(matches: list[dict], settings: Settings, request_id: str) -> list[dict]:
    """Deterministic relevance grading. Extension point for the validator track."""
    return retrieval.filter_by_relevance(matches, settings, request_id)


async def grade(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Keep relevant chunks and choose the next step: generate, retry, or no_context.

    A retry only happens when chunks existed but none were close enough and the
    attempt budget allows it.
    """
    ctx = runtime.context
    settings = get_settings()
    matches = state.get("matches", [])
    try:
        relevant = grade_matches(matches, settings, ctx.request_id)
    except Exception as exc:
        logger.warning("rag_graph.grade.fallback id=%s error=%s", ctx.request_id, exc)
        relevant = matches
    if relevant:
        next_step = "refine"
    elif (
        state.get("retrieved_raw", 0) > 0                      # something exists, just not close enough
        and state.get("attempts", 0) < max_attempts(settings)
    ):
        next_step = "rewrite_query"
    elif sheets.is_notes(state["route"].tool.id) and settings.notes_document_selection:
        # /notes can still find material through the course's document list
        # (file names and headings); notes_gather ends in no_context if not.
        next_step = "refine"
    else:
        next_step = "no_context"
    return {"matches": relevant, "grade": "relevant" if relevant else "poor", "next_step": next_step}


def after_grade(state: RagState) -> str:
    """Edge: the next_step chosen by grade."""
    return state["next_step"]


async def _rerank(question: str, matches: list[dict], limit: int, ctx: RagContext) -> list[dict]:
    """Ask the LLM to order the candidates; unknown or missing numbers keep the fused order.

    The model only reorders passages it was shown, so it can never add a chunk.
    """
    listing = "\n\n".join(
        f"[{i}] {(m['metadata'].get('heading') or '').strip()}\n{m['text'][:RERANK_EXCERPT_CHARS]}".strip()
        for i, m in enumerate(matches, 1)
    )
    result = await llm_provider.generate_structured(
        _aux_messages("rerank.md", question=question, passages=listing, limit=str(limit)),
        Ranking, ctx.provider, ctx.model, timeout=get_settings().rag_aux_timeout_seconds,
        fallback=ctx.fallback,
    )
    chosen = [n - 1 for n in dict.fromkeys(result.ranking) if 1 <= n <= len(matches)]
    rest = [i for i in range(len(matches)) if i not in set(chosen)]
    return [matches[i] for i in chosen + rest]


async def refine(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Turn the relevant candidates into the passages the model sees.

    1. Rerank with one LLM call when more than top_k candidates are relevant
       (RAG_RERANK; fails open to the fused order).
    2. Keep the best top_k.
    3. Merge the best hits with their neighbouring chunks.
    """
    ctx = runtime.context
    settings = get_settings()
    matches = state["matches"]
    limit = final_top_k(state, settings)
    update: dict = {}
    if settings.rag_rerank and len(matches) > limit:
        try:
            matches = await _rerank(state["question"], matches, limit, ctx)
        except Exception as exc:  # fail open; CancelledError is not an Exception
            logger.warning("rag_graph.rerank.fallback id=%s error=%s", ctx.request_id, exc)
        update["llm_calls"] = 1
    matches = matches[:limit]

    loop = asyncio.get_running_loop()
    executor = retrieval.get_retrieval_executor()
    passages = await loop.run_in_executor(executor, vector_store.expand_with_neighbours, matches,
                                          ctx.course_id, settings.retrieval_neighbour_hits)
    chat_logger.info("chat.retrieval.refined id=%s candidates=%s passages=%s chunks=%s",
                     ctx.request_id, len(state["matches"]), len(passages),
                     retrieval.chunk_count(passages))
    tool_id = state["route"].tool.id
    next_step = ("notes_gather" if sheets.is_notes(tool_id)
                 else "practice_quiz" if quizzes.is_quiz(tool_id)
                 else "flashcards" if decks.is_flashcards(tool_id) else "generate")
    if exams.is_exam(tool_id):
        # Past-paper blueprints are read for this request's course only (from
        # runtime.context). Without any, exam_plan is None and the paper's
        # structure is designed from the retrieved notes instead.
        next_step = "exam_paper"
        update["exam_plan"] = await loop.run_in_executor(executor, blueprints.course_plan,
                                                         ctx.course_id)
    return {**update, "matches": passages, "next_step": next_step}


def after_refine(state: RagState) -> str:
    """Edge: generate, notes_gather for /notes, practice_quiz for /quiz, flashcards for
    /flashcards, or exam_paper for /exam."""
    return state["next_step"]


async def notes_gather(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """/notes: add the course documents/sections that fit the request to the vector hits.

    1. List this course's searchable documents with their headings (access
       filter of runtime.context's course only).
    2. One LLM call picks documents or sections and says whether the request
       is broad or focused; it can only pick from that list (fails open).
    3. Merge with the refined vector hits, deduplicated, in course order.
    4. Offer figures whose vectors are close to the gathered text.
    Nothing gathered at all (no hits, nothing picked) ends in no_context.
    """
    ctx = runtime.context
    settings = get_settings()
    loop = asyncio.get_running_loop()
    executor = retrieval.get_retrieval_executor()
    hits = state.get("matches", [])
    documents = []
    if ctx.include_course_documents and settings.notes_document_selection:
        documents = await loop.run_in_executor(executor, vector_store.course_documents, ctx.course_id)
    # The original request (route.question) describes what to cover, not the search query.
    scope, selections, calls = await notes_material.select_documents(
        state["route"].question, state.get("history", []), documents, ctx.provider, ctx.model,
        ctx.fallback, settings, ctx.request_id)
    passages = await loop.run_in_executor(
        executor, notes_material.gather, hits, selections, scope, ctx.course_id, documents,
        settings, ctx.request_id)
    queries = state.get("search_queries") or [state.get("search_query") or state["route"].question]
    figures = await loop.run_in_executor(
        executor, api_usage.bind(notes_material.select_figures), passages, queries,
        ctx.course_id, ctx.include_course_documents, settings, ctx.request_id)
    chat_logger.info("chat.notes.gathered id=%s scope=%s documents=%s hits=%s selected=%s "
                     "passages=%s chunks=%s figures=%s", ctx.request_id, scope, len(documents),
                     len(hits), len(selections), len(passages), retrieval.chunk_count(passages),
                     len(figures))
    return {"matches": passages, "notes_scope": scope, "sheet_figures": figures,
            "next_step": "study_sheet" if passages else "no_context", "llm_calls": calls}


def after_notes_gather(state: RagState) -> str:
    """Edge: study_sheet, or no_context when nothing at all was found for /notes."""
    return state["next_step"]


async def _write_sheet(question: str, passages: list[dict], figures: list[dict], scope: str,
                       history: list[dict], ctx: RagContext, settings: Settings
                       ) -> tuple[sheets.StudySheet, int]:
    """The sheet from one call, or from one call per batch plus one combining call.

    Batches run one at a time so a long request never floods the provider.
    Returns the sheet and the number of LLM calls made.
    """
    groups = notes_material.batches(passages, max(1000, settings.notes_batch_chars))
    groups = groups[:max(1, settings.notes_max_batches)]   # gather already caps the total
    if len(groups) == 1:
        context = notes_material.batch_context(groups[0], 0, figures)
        sheet = await sheets.generate_study_sheet(question, context, history, ctx.provider,
                                                  ctx.model, ctx.fallback, scope)
        return sheet, 1
    partials, start = [], 0
    for number, group in enumerate(groups, 1):
        context = notes_material.batch_context(group, start, figures)
        start += len(group)
        partials.append(await sheets.generate_study_sheet(
            question, context, history, ctx.provider, ctx.model, ctx.fallback, scope,
            part=(number, len(groups))))
    useful = [p for p in partials if p.has_content()]
    if not useful:
        return partials[0], len(groups)
    if len(useful) == 1:
        return useful[0], len(groups)
    sheet = await sheets.combine_study_sheets(question, useful, history, ctx.provider, ctx.model,
                                              ctx.fallback, scope)
    return sheet, len(groups) + 1


async def study_sheet(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """/notes: check the material is sufficient, then generate the study sheet content.

    Too little material on a normal search asks the student before widening it
    (needs_expansion); too little after a widened search is reported honestly
    (insufficient). Either way no sheet is made. Long material is written in
    batches and combined (see _write_sheet). Only figures that were offered
    are kept. The PDF itself is rendered by the chat endpoint, not here.
    """
    ctx = runtime.context
    settings = get_settings()
    matches = state["matches"]
    question = state["route"].question
    expanded = bool(state.get("expanded"))
    scope = state.get("notes_scope") or "focused"
    limited = {"matches": [], "sources": [], "context": "", "study_sheet": None,
               "sheet_figures": [],
               "answer": (sheets.still_limited_message(question) if expanded
                          else sheets.ask_to_expand_message(question)),
               "outcome": "insufficient" if expanded else "needs_expansion"}
    if not sheets.enough_material(matches, settings):
        chat_logger.info("chat.study_sheet.limited id=%s chunks=%s expanded=%s reason=too_little",
                         ctx.request_id, len(matches), expanded)
        return limited

    context, sources = retrieval.build_context_and_sources(matches)
    offered = state.get("sheet_figures") or []
    started = time.perf_counter()
    chat_logger.info("chat.llm.start id=%s provider=%s model=%s task=study_sheet scope=%s",
                     ctx.request_id, ctx.provider, ctx.model, scope)
    # Uses the original question (route.question), never the rewritten search query.
    sheet, calls = await _write_sheet(question, matches, offered, scope, state.get("history", []),
                                      ctx, settings)
    chat_logger.info("chat.llm.finish id=%s task=study_sheet coverage=%s calls=%s duration_ms=%.2f",
                     ctx.request_id, sheet.coverage, calls, (time.perf_counter() - started) * 1000)
    if sheet.coverage == "limited" or not sheet.has_content():
        chat_logger.info("chat.study_sheet.limited id=%s chunks=%s expanded=%s reason=model",
                         ctx.request_id, len(matches), expanded)
        return {**limited, "llm_calls": calls}
    placed = sheets.placed_figures(sheet, offered)
    chat_logger.info("chat.study_sheet.figures id=%s offered=%s placed=%s",
                     ctx.request_id, len(offered), len(placed))
    return {"study_sheet": sheet, "context": context, "sources": sources, "answer": "",
            "sheet_figures": placed, "outcome": "study_sheet", "llm_calls": calls}


async def practice_quiz(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """/quiz: check the material can support 10 questions, then generate and validate the quiz.

    Too little material (by the deterministic minimum or the model's judgement)
    offers a broader topic on a normal search (needs_expansion) and is reported
    honestly after a broadened one (insufficient). An invalid quiz is retried
    once with the reason; a second invalid quiz ends as quiz_failed. Only counts
    are logged, never quiz content.
    """
    ctx = runtime.context
    settings = get_settings()
    matches = state["matches"]
    question = state["route"].question
    expanded = bool(state.get("expanded"))

    def limited(supported: int, topic: str, llm_calls: int = 0) -> dict:
        chat_logger.info("chat.quiz.limited id=%s chunks=%s expanded=%s supported=%s",
                         ctx.request_id, len(matches), expanded, supported)
        update = {"matches": [], "sources": [], "context": "", "quiz": None,
                  "broader_topic": "" if expanded else topic,
                  "answer": (quizzes.still_limited_message(question) if expanded
                             else quizzes.ask_to_expand_message(question, supported, topic)),
                  "outcome": "insufficient" if expanded else "needs_expansion"}
        return {**update, "llm_calls": llm_calls} if llm_calls else update

    if not quizzes.enough_material(matches, settings):
        return limited(quizzes.estimated_questions(matches, settings), quizzes.broader_topic(matches))

    context, sources = retrieval.build_context_and_sources(matches)
    history = state.get("history", [])
    problem, calls = "", 0
    for attempt in (1, 2):  # first try plus one retry on an invalid quiz
        started = time.perf_counter()
        chat_logger.info("chat.llm.start id=%s provider=%s model=%s task=practice_quiz attempt=%s",
                         ctx.request_id, ctx.provider, ctx.model, attempt)
        # Uses the original (or approved broader) topic, never the rewritten search query.
        draft = await quizzes.generate_draft(question, context, history, ctx.provider, ctx.model,
                                             ctx.fallback, problem=problem)
        calls += 1
        chat_logger.info("chat.llm.finish id=%s task=practice_quiz coverage=%s questions=%s "
                         "duration_ms=%.2f", ctx.request_id, draft.coverage, len(draft.questions),
                         (time.perf_counter() - started) * 1000)
        if draft.is_limited():
            supported = max(0, min(quizzes.QUESTION_COUNT - 1, draft.supported_questions))
            topic = quizzes.clean_topic(draft.broader_topic) or quizzes.broader_topic(matches)
            return limited(supported, topic, calls)
        try:
            quiz = quizzes.build_quiz(draft, matches, question)
        except ValidationError as exc:
            problem = quizzes.describe_problem(exc)
            chat_logger.warning("chat.quiz.invalid id=%s attempt=%s errors=%s",
                                ctx.request_id, attempt, exc.error_count())
            continue
        cited = quizzes.cited_pages(quiz)
        used = [source for source in sources if (source.filename, source.page) in cited]
        return {"quiz": quiz, "context": context, "sources": used or sources,
                "answer": quizzes.ready_message(quiz.title), "outcome": "quiz", "llm_calls": calls}
    return {"matches": [], "sources": [], "context": "", "quiz": None,
            "answer": quizzes.failed_message(), "outcome": "quiz_failed", "llm_calls": calls}


async def flashcards(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """/flashcards: check there is enough material, then generate and validate the deck.

    The deck has 3 to the requested number of cards (default 5, at most 15).
    Too little material, by the deterministic minimum or a limited draft with
    fewer than 3 cards, is reported honestly (insufficient); there is no
    pending action. An invalid deck is retried once with the reason; a second
    invalid deck ends as flashcards_failed. Only counts are logged, never card text.
    """
    ctx = runtime.context
    settings = get_settings()
    matches = state["matches"]
    question = state["route"].question          # never the rewritten search query
    requested = decks.requested_count(question)
    limited = {"matches": [], "sources": [], "context": "", "flashcards": None,
               "answer": decks.limited_message(question), "outcome": "insufficient"}
    if not decks.enough_material(matches, settings):
        chat_logger.info("chat.flashcards.limited id=%s chunks=%s reason=too_little",
                         ctx.request_id, len(matches))
        return limited

    context, sources = retrieval.build_context_and_sources(matches)
    history = state.get("history", [])
    problem, calls = "", 0
    for attempt in (1, 2):  # first try plus one retry on an invalid deck
        started = time.perf_counter()
        chat_logger.info("chat.llm.start id=%s provider=%s model=%s task=flashcards attempt=%s "
                         "requested=%s", ctx.request_id, ctx.provider, ctx.model, attempt, requested)
        draft = await decks.generate_draft(question, context, history, requested, ctx.provider,
                                           ctx.model, ctx.fallback, problem=problem)
        calls += 1
        chat_logger.info("chat.llm.finish id=%s task=flashcards coverage=%s cards=%s "
                         "duration_ms=%.2f", ctx.request_id, draft.coverage, len(draft.cards),
                         (time.perf_counter() - started) * 1000)
        if draft.coverage == "limited" and len(draft.cards) < decks.MIN_CARDS:
            chat_logger.info("chat.flashcards.limited id=%s chunks=%s reason=model",
                             ctx.request_id, len(matches))
            return {**limited, "llm_calls": calls}
        try:
            deck = decks.build_deck(draft, matches, question, requested)
        except ValidationError as exc:
            problem = decks.describe_problem(exc)
            chat_logger.warning("chat.flashcards.invalid id=%s attempt=%s errors=%s",
                                ctx.request_id, attempt, exc.error_count())
            continue
        cited = decks.cited_pages(deck)
        used = [source for source in sources if (source.filename, source.page) in cited]
        return {"flashcards": deck, "context": context, "sources": used or sources,
                "answer": decks.ready_message(deck.title, len(deck.cards)),
                "outcome": "flashcards", "llm_calls": calls}
    return {"matches": [], "sources": [], "context": "", "flashcards": None,
            "answer": decks.failed_message(), "outcome": "flashcards_failed", "llm_calls": calls}


async def exam_paper(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """/exam: write a new paper as a PDF.

    With past papers it follows the course's past-paper format; without them
    (exam_plan is None) the model designs the structure from the retrieved
    notes, guided by their topic outline. Too little material, by the
    deterministic minimum or the model's judgement,
    is reported honestly (insufficient); there is no pending action. A paper
    that breaks the structure is retried once with the reason; a second
    invalid paper ends as exam_failed. Only counts are logged, never questions.
    The PDF is rendered by the chat endpoint, not here.
    """
    ctx = runtime.context
    settings = get_settings()
    matches = state["matches"]
    plan = state.get("exam_plan")
    past_papers = plan is not None
    question = state["route"].question          # never the rewritten search query
    limited = {"matches": [], "sources": [], "context": "", "exam_paper": None,
               "answer": exams.limited_message(question, past_papers), "outcome": "insufficient"}
    if not exams.enough_material(matches, settings):
        chat_logger.info("chat.exam.limited id=%s chunks=%s reason=too_little",
                         ctx.request_id, len(matches))
        return limited

    context, sources = retrieval.build_context_and_sources(matches)
    outline = "" if past_papers else exams.material_outline(matches)
    history = state.get("history", [])
    problem, calls = "", 0
    for attempt in (1, 2):  # first try plus one retry on an invalid paper
        started = time.perf_counter()
        chat_logger.info("chat.llm.start id=%s provider=%s model=%s task=exam_paper attempt=%s "
                         "past_papers=%s planned_questions=%s", ctx.request_id, ctx.provider,
                         ctx.model, attempt, past_papers,
                         plan.question_count() if past_papers else "n/a")
        draft = await exams.generate_draft(question, context, history, plan, ctx.provider,
                                           ctx.model, ctx.fallback, problem=problem,
                                           outline=outline)
        calls += 1
        chat_logger.info("chat.llm.finish id=%s task=exam_paper coverage=%s sections=%s "
                         "custom=%s duration_ms=%.2f", ctx.request_id, draft.coverage,
                         len(draft.sections), draft.custom_structure,
                         (time.perf_counter() - started) * 1000)
        if draft.coverage == "limited":
            chat_logger.info("chat.exam.limited id=%s chunks=%s reason=model",
                             ctx.request_id, len(matches))
            return {**limited, "llm_calls": calls}
        try:
            paper = exams.build_paper(draft, plan, matches, question)
        except (ValidationError, exams.ExamPaperInvalid) as exc:
            problem = exams.describe_problem(exc)
            chat_logger.warning("chat.exam.invalid id=%s attempt=%s", ctx.request_id, attempt)
            continue
        cited = exams.cited_pages(paper)
        used = [source for source in sources if (source.filename, source.page) in cited]
        return {"exam_paper": paper, "context": context, "sources": used or sources,
                "answer": "", "outcome": "exam_paper", "llm_calls": calls}
    return {"matches": [], "sources": [], "context": "", "exam_paper": None,
            "answer": exams.failed_message(past_papers), "outcome": "exam_failed", "llm_calls": calls}


async def generate(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Build the [S1..Sn] context and sources, add approved figures, then generate the answer.

    Figure candidates (image search and the passages' own pages) are judged one
    by one against the question (figure_relevance); only approved ones are
    listed to the model in a "Figures" section as ``[IMGn]`` with what they
    show. Afterwards only figures the answer actually places are kept, so an
    answer never comes with figures the model did not choose.
    """
    ctx = runtime.context
    started = time.perf_counter()
    queries = list(dict.fromkeys([state["question"], *(state.get("search_queries") or [])]))
    images, figure_calls = await figure_relevance.select_figures(
        state["question"], queries, state["matches"], ctx.course_id, ctx.include_course_documents,
        ctx.provider, ctx.model, ctx.fallback, request_id=ctx.request_id, user_id=ctx.user_id,
        session_id=ctx.session_id)
    chat_logger.info("chat.figures.checked id=%s approved=%s judge_calls=%s", ctx.request_id,
                     len(images), figure_calls)
    context, sources = retrieval.build_context_and_sources(state["matches"], images)
    history = state.get("history", [])
    chat_logger.info(
        "chat.context.ready id=%s chunks=%s sources=%s context_chars=%s history_messages=%s duration_ms=%.2f",
        ctx.request_id, len(state["matches"]), len(sources), len(context), len(history),
        (time.perf_counter() - started) * 1000,
    )
    started = time.perf_counter()
    chat_logger.info("chat.llm.start id=%s provider=%s model=%s", ctx.request_id, ctx.provider, ctx.model)
    # Generation always uses the original question (route.question), never the search query.
    with api_usage.operation("answer_generation"):
        answer = await llm_provider.generate_answer_async(
            route=state["route"], context=context, history=history,
            provider=ctx.provider, model=ctx.model, fallback=ctx.fallback,
        )
    marker_stats: dict = {}
    answer, images = document_images.resolve_markers(answer, images, stats=marker_stats)
    chat_logger.info("chat.llm.finish id=%s answer_chars=%s images=%s placed=%s duration_ms=%.2f",
                     ctx.request_id, len(answer), len(images), sum(i["placed"] for i in images),
                     (time.perf_counter() - started) * 1000)
    if marker_stats.get("over_limit"):
        # Counts only: the model placed more figures than the answer may show.
        chat_logger.info("chat.figures.over_limit id=%s dropped=%s limit=%s", ctx.request_id,
                         marker_stats["over_limit"], document_images.MAX_PLACED_PER_ANSWER)
    # Only figures the answer shows are returned; unplaced ones are never displayed.
    images = [image for image in images if image["placed"]]
    # Split sources into cited ("Sources") and retrieved-only ("Also read") for Moodle.
    sources = retrieval.mark_cited(answer, sources)
    return {"answer": answer, "context": context, "sources": sources, "images": images,
            "outcome": "answered", "llm_calls": 1 + figure_calls}


async def validate(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Grounding validation hook. Pass-through until the validator track."""
    return {"validation": None}


async def no_context(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Return the standard no-relevant-text answer; the model is never asked to guess."""
    chat_logger.info("chat.no_context id=%s attempts=%s", runtime.context.request_id, state.get("attempts", 0))
    return {"answer": retrieval.NO_CONTEXT_ANSWER, "matches": [], "sources": [], "context": "",
            "outcome": "no_context"}


async def finalize(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Terminal node; the response is built from the final state by the chat endpoint."""
    return {}
