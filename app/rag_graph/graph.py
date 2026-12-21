"""Chat workflow as a LangGraph StateGraph.

START → classify ─conversational─► conversational_reply ─────────────────────────────► finalize → END
            │ course_question
            ▼
        rewrite_query → retrieve → grade ─relevant─► refine → generate → validate ─────► finalize
            ▲    │ same query as before   │ poor, retry allowed
            │    └──────────────────────────────────────► no_context ──────────► finalize
            └────────────────────────┘ poor, exhausted ─► no_context

retrieve: hybrid dense + keyword search for the query and any sub-queries.
refine: LLM rerank (when more candidates than top_k), cut to top_k, then
neighbour expansion.

/notes (note_making): grade ─► refine ─► notes_gather ─► study_sheet ─► finalize. grade (and
rewrite_query, for a repeated query) also sends a poor, exhausted /notes search to refine
(instead of no_context), so the course's own document list can still be used. notes_gather asks the model which of this course's documents
or sections fit (broad or focused request), merges them with the vector hits in course order and
offers figures that are close to that text by vector; with nothing gathered at all it ends in
no_context. study_sheet writes StudySheet content (in batches plus one combining call when the
material is long; the endpoint renders the PDF) or, when the material is too thin, asks to
widen the search (needs_expansion) or reports it (insufficient).

/quiz (practice_quiz): grade ─relevant─► refine ─► practice_quiz ─► finalize. practice_quiz
produces a validated PracticeQuiz (one retry on an invalid quiz, else quiz_failed) or, when
the material is too thin, offers a broader topic (needs_expansion) or reports it (insufficient).

/flashcards (flashcards): grade ─relevant─► refine ─► flashcards ─► finalize. flashcards
produces a validated FlashcardDeck of 3 to the requested number of cards (one retry on an
invalid deck, else flashcards_failed); too little material is reported (insufficient), with
no pending action.

/exam (exam_generation): grade ─relevant─► refine ─► exam_paper ─► finalize. refine merges the
course's enabled past-paper blueprints (exam_plan, None without any); exam_paper writes a new
paper in that structure or, without blueprints, in a structure designed from the retrieved notes'
topics (one retry on an invalid paper, else exam_failed), and the endpoint renders the PDF; too
little material is reported (insufficient).
"""
import functools
import logging
import time

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.prompts.prompt_router import RouteResult
from app.rag_graph import nodes
from app.rag_graph.context import RagContext
from app.rag_graph.state import RagState

logger = logging.getLogger("app.rag_graph")
RECURSION_LIMIT = 25


def _timed(name: str, node):
    """Wrap a node to log its duration and append its name to ``state["trace"]``."""
    @functools.wraps(node)
    async def wrapper(state: RagState, runtime: Runtime[RagContext]) -> dict:
        """Run the wrapped node, then record timing and trace."""
        started = time.perf_counter()
        update = dict(await node(state, runtime))
        logger.info("rag_graph.node.finish id=%s node=%s duration_ms=%.2f",
                    runtime.context.request_id, name, (time.perf_counter() - started) * 1000)
        update["trace"] = [name]
        return update
    return wrapper


def build_graph():
    """Wire the nodes and conditional edges shown in the module docstring and compile the graph."""
    graph = StateGraph(RagState, context_schema=RagContext)
    for name in ("classify", "conversational_reply", "rewrite_query", "retrieve", "grade",
                 "refine", "generate", "validate", "notes_gather", "study_sheet", "practice_quiz",
                 "flashcards", "exam_paper", "no_context", "finalize"):
        graph.add_node(name, _timed(name, getattr(nodes, name)))
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", nodes.after_classify,
                                ["conversational_reply", "rewrite_query"])
    graph.add_edge("conversational_reply", "finalize")
    graph.add_conditional_edges("rewrite_query", nodes.after_rewrite,
                                ["retrieve", "no_context", "refine"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", nodes.after_grade,
                                ["refine", "rewrite_query", "no_context"])
    graph.add_conditional_edges("refine", nodes.after_refine,
                                ["generate", "notes_gather", "practice_quiz", "flashcards",
                                 "exam_paper"])
    graph.add_conditional_edges("notes_gather", nodes.after_notes_gather,
                                ["study_sheet", "no_context"])
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", "finalize")
    graph.add_edge("no_context", "finalize")
    graph.add_edge("study_sheet", "finalize")
    graph.add_edge("practice_quiz", "finalize")
    graph.add_edge("flashcards", "finalize")
    graph.add_edge("exam_paper", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


RAG_GRAPH = build_graph()


async def run_rag_graph(route: RouteResult, history: list[dict], context: RagContext,
                        expanded: bool = False) -> RagState:
    """Run the workflow for one chat request and return the final state.

    ``expanded`` is set only after the student approved a wider /notes search or a
    broader /quiz topic.
    """
    started = time.perf_counter()
    result = await RAG_GRAPH.ainvoke(
        {"question": route.question, "history": history, "route": route,
         "attempts": 0, "trace": [], "llm_calls": 0, "expanded": expanded},
        context=context,
        config={"recursion_limit": RECURSION_LIMIT},
    )
    logger.info(
        "rag_graph.finish id=%s outcome=%s path=%s attempts=%s llm_calls=%s classified_by=%s duration_ms=%.2f",
        context.request_id, result.get("outcome"), ">".join(result.get("trace", [])),
        result.get("attempts", 0), result.get("llm_calls", 0), result.get("classified_by"),
        (time.perf_counter() - started) * 1000,
    )
    return result
