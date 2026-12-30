"""Retrieval helpers shared by the chat endpoint and the RAG graph."""
import re
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

from app.config import Settings, get_settings
from app.schemas import SourceItem
from app.retrieval import vector_store

logger = logging.getLogger("app.api.chat")

NO_CONTEXT_ANSWER = (
    "I couldn't find relevant text in the documents available to you "
    "for this course. Upload or index course materials first, or try a "
    "more specific question."
)

# Retrieval uses Chroma's synchronous client and synchronous embedding SDKs.
# Keep this I/O-heavy work off the event loop and independent of Starlette's
# smaller default worker pool. Tune with RETRIEVAL_WORKERS for the host.
# Created lazily so an app shutdown (lifespan) can stop it and a later
# startup in the same process gets a fresh pool.
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def get_retrieval_executor() -> ThreadPoolExecutor:
    """Return the shared retrieval thread pool, creating it on first use."""
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=max(1, get_settings().retrieval_workers),
                thread_name_prefix="rag-retrieval",
            )
        return _executor


def shutdown_retrieval_executor() -> bool:
    """Stop the pool without waiting for in-flight searches. Returns False if none was running."""
    global _executor
    with _executor_lock:
        executor, _executor = _executor, None
    if executor is None:
        return False
    executor.shutdown(wait=False, cancel_futures=True)
    return True


_warned_uncalibrated: set[tuple[str, str]] = set()


def enabled_only(matches: list[dict]) -> list[dict]:
    """Keep matches whose document is enabled for retrieval (missing flag means enabled)."""
    return [match for match in matches if match["metadata"].get("retrieval_enabled", True)]


def filter_by_relevance(matches: list[dict], settings: Settings, request_id: str) -> list[dict]:
    """Drop chunks too far from the question (cosine distance above the threshold)."""
    if not matches:
        return matches
    threshold = settings.resolved_retrieval_max_distance
    if threshold <= 0:
        embedding = (settings.embedding_provider.lower(), settings.resolved_embedding_model)
        if settings.retrieval_max_distance is None and embedding not in _warned_uncalibrated:
            _warned_uncalibrated.add(embedding)
            logger.warning(
                "chat.retrieval.threshold_disabled embedding=%s/%s reason=uncalibrated_model "
                "(set RETRIEVAL_MAX_DISTANCE to enable)", *embedding,
            )
        return matches
    kept = [m for m in matches if m.get("distance") is None or m["distance"] <= threshold]
    distances = [m["distance"] for m in matches if m.get("distance") is not None]
    logger.info(
        "chat.retrieval.filtered id=%s dropped=%s kept=%s threshold=%.3f best_distance=%s",
        request_id, len(matches) - len(kept), len(kept), threshold,
        f"{min(distances):.3f}" if distances else "n/a",
    )
    return kept


def chunk_count(matches: list[dict]) -> int:
    """Chunks behind the passages: a merged passage counts every chunk it contains."""
    return sum(int(match.get("chunk_count", 1)) for match in matches)


def page_passages(chunks: list[dict], split_headings: bool = False,
                  max_chars: int | None = None) -> list[dict]:
    """Merge consecutive chunks of one document page into one passage, in the given order.

    ``chunks`` are rows with a ``chunk_index`` (e.g. from ordered_document_chunks).
    A chunk joins the previous passage when it is the same document and page
    and directly follows it. ``split_headings`` also starts
    a new passage at a heading change; ``max_chars`` caps a passage's length.
    Each passage records ``chunk_count``, ``chunk_range``, ``chunk_ends`` and
    ``chunk_ids``.
    """
    passages: list[dict] = []
    for chunk in chunks:
        metadata = chunk["metadata"]
        index = metadata["chunk_index"]
        last = passages[-1] if passages else None
        joins = (
            last is not None
            and last["metadata"].get("document_id") == metadata.get("document_id")
            and last["metadata"].get("page") == metadata.get("page")
            and last["chunk_range"][1] == index - 1
            and (not split_headings
                 or str(last["metadata"].get("heading") or "") == str(metadata.get("heading") or ""))
            and (max_chars is None or len(last["text"]) + len(chunk["text"]) <= max_chars)
        )
        if joins:
            last["text"] = vector_store.merge_chunk_texts(last["text"], chunk["text"])
            last["chunk_count"] += 1
            last["chunk_range"] = (last["chunk_range"][0], index)
            last["chunk_ends"][index] = len(last["text"])
            last["chunk_ids"].append(chunk["chunk_id"])
        else:
            passages.append({**chunk, "distance": None, "chunk_count": 1, "chunk_range": (index, index),
                             "chunk_ends": {index: len(chunk["text"])},
                             "chunk_ids": [chunk["chunk_id"]]})
    return passages


def _clean_line(text: str | None, limit: int) -> str:
    """Document-derived text on one line, without square brackets (they look like markers)."""
    text = " ".join(re.sub(r"[\[\]]+", " ", text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def figures_block(images: list[dict]) -> str:
    """The "Figures" section listing approved figures: marker, place, caption and what it shows."""
    if not images:
        return ""
    lines = ["Figures (checked as relevant to this question; placing them is optional). "
             "To show one, write its marker exactly as listed, e.g. [IMG1], alone on its own line; "
             "do not cite it as \"Fig. N\" and do not copy this list into your answer:"]
    for image in images:
        place = [f"File: {image.get('filename') or 'Unknown'}",
                 f"page/slide: {image.get('page') or 'not available'}"]
        if image.get("heading"):
            place.append(f"section: {_clean_line(image['heading'], 200)}")
        lines.append(f"[{image['marker']}] " + "; ".join(place))
        if image.get("passage"):
            lines.append(f"Belongs with: [S{image['passage']}] (place it right after the part "
                         "of your answer that explains that passage)")
        original = image.get("original_caption")
        generated = image.get("generated_caption")
        if "original_caption" not in image:           # older callers: one caption field
            caption = image.get("caption")
            if caption and caption != image.get("description") and not _GENERIC_LABEL.match(caption):
                original = caption
        if original:
            lines.append(f"Caption: {_clean_line(original, 300)}")
        if generated and generated != original:
            lines.append(f"Summary: {_clean_line(generated, 300)}")
        if image.get("description"):
            lines.append(f"Shows: {_clean_line(image['description'], 1500)}")
        if image.get("visible_text"):
            lines.append(f"Text in the figure: {_clean_line(image['visible_text'], 500)}")
        if image.get("reason"):
            lines.append(f"Why it helps: {_clean_line(image['reason'], 300)}")
    return "\n".join(lines)


# document_images.label() fallback for a figure with no caption and no description.
_GENERIC_LABEL = re.compile(r"^image(?: on page \d+)?$")


def build_context_and_sources(matches: list[dict],
                              images: list[dict] | None = None) -> tuple[str, list[SourceItem]]:
    """Number passages [S1..Sn] and group them into one source per document page.

    ``images`` (approved by figure_relevance) are listed after the passages in
    a separate "Figures" section as ``[IMGn]`` with what they show, so the
    model can place them in the answer. Passage text is never changed.
    """
    passages, sources, source_indexes = [], [], {}
    for i, match in enumerate(matches, 1):
        metadata = match["metadata"]
        page = metadata.get("page", -1)
        page = page if isinstance(page, int) and page > 0 else None
        document_id = str(metadata.get("document_id", ""))
        heading = str(metadata.get("heading") or "")
        passages.append(
            f"[S{i}] File: {metadata.get('filename', 'Unknown')}; "
            f"page/slide: {page or 'not available'}"
            + (f"; section: {heading}" if heading else "")
            + f"\n{match['text'].strip()}"
        )
        key = (document_id, page)
        source_index = source_indexes.get(key)
        if source_index is None:
            sources.append(
                SourceItem(
                    document_id=document_id,
                    filename=str(metadata.get("filename", "Unknown")),
                    page=page,
                    chunk_id=match["chunk_id"],
                    excerpt=match["text"][:350],
                    markers=[f"S{i}"],
                )
            )
            source_indexes[key] = len(sources) - 1
        else:
            sources[source_index].markers.append(f"S{i}")
    block = figures_block(images or [])
    return "\n\n".join(passages + ([block] if block else [])), sources


# A bracketed group in the answer, e.g. "[S1]" or "[S1, S3]".
_CITATION_GROUP = re.compile(r"\[([^\[\]]*)\]")
_PASSAGE_MARKER = re.compile(r"\bS(\d+)\b")


def cited_markers(answer: str) -> set[str]:
    """Passage markers (``S1``, ``S3`` ...) the answer cites inside square brackets."""
    return {f"S{number}" for group in _CITATION_GROUP.findall(answer)
            for number in _PASSAGE_MARKER.findall(group)}


def mark_cited(answer: str, sources: list[SourceItem]) -> list[SourceItem]:
    """Set ``cited`` on each source: True if the answer cites any of its markers.

    Uncited sources are kept (shown as "Also read"); order is unchanged.
    """
    cited = cited_markers(answer)
    for source in sources:
        source.cited = any(marker in cited for marker in source.markers)
    return sources
