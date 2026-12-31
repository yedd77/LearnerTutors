"""ChromaDB storage: one collection per embedding model, course-scoped search.

Every chunk stores ``document_id``, ``filename``, ``course_id``, ``owner_id``,
``visibility`` ("course"), ``retrieval_enabled``, ``page``, ``heading`` and
``chunk_index`` (its position in the document; absent on chunks indexed before
it existed). Chunks are embedded with their document title and heading in
front, so short chunks still carry their topic. Search always filters on
course, retrieval flag and visibility.
"""
import hashlib
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Callable, Optional
import chromadb
from app.config import get_settings
from app.retrieval import keyword_index
from app.ingestion.index_jobs import IndexCancelled
from app.providers import api_usage
from app.providers.embedding_provider import embed_texts

_client = None
_collection = None
_collection_identity = None     # embedding identity the open collection belongs to
_collection_name = None
_image_collection = None        # image records (see the image index section below)
_retrieval_metadata_migrated = False
_lock = threading.Lock()
logger = logging.getLogger(__name__)

def reset_vector_store_cache() -> None:
    """Reopen Chroma on the next operation after embedding configuration changes."""
    global _client, _collection, _collection_identity, _retrieval_metadata_migrated
    global _collection_name, _image_collection
    with _lock:
        _client = None
        _collection = None
        _collection_identity = None
        _collection_name = None
        _image_collection = None
        _retrieval_metadata_migrated = False
    keyword_index.invalidate_course()



class DocumentCourseConflictError(ValueError):
    """Raised when a document ID is already owned by another course."""

# Return the persistent ChromaDB collection, initializing it if necessary.
def get_collection():
    """Return the persistent ChromaDB collection for the active embedding identity.

    Moodle can change the embedding provider/model at runtime, and every worker
    notices through ``get_settings()``; the collection is reopened when the
    identity no longer matches the one it was opened for.
    """
    global _client, _collection, _collection_identity, _retrieval_metadata_migrated
    global _collection_name, _image_collection

    with _lock:
        settings = get_settings()
        if _collection is not None and _collection_identity != settings.embedding_identity:
            logger.info("Chroma collection switch: embedding configuration changed.")
            _collection = None
            _image_collection = None
            _retrieval_metadata_migrated = False
        if _collection is None:
            initialization_started = time.perf_counter()
            _client = chromadb.PersistentClient(
                path=settings.chroma_absolute_path
            )
            # Keep each embedding space isolated so vectors from different
            # models are never compared against one another.
            embedding_provider = settings.embedding_provider.lower()
            embedding_model = settings.resolved_embedding_model
            identity = settings.embedding_identity
            suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
            model_slug = re.sub(r"[^a-zA-Z0-9_]", "_", embedding_model)[:16].strip("_")
            collection_name = f"{settings.chroma_collection[:25]}_{embedding_provider}_{model_slug}_{suffix}"[:63]
            _collection = _client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_provider": embedding_provider,
                    "embedding_model": embedding_model,
                },
            )
            _collection_identity = identity
            _collection_name = collection_name
            logger.info(
                "Chroma collection opened name=%s provider=%s model=%s duration_ms=%.2f",
                collection_name,
                embedding_provider,
                embedding_model,
                (time.perf_counter() - initialization_started) * 1000,
            )

        # Preserve retrieval access for chunks indexed before this feature.
        if not _retrieval_metadata_migrated:
            migration_started = time.perf_counter()
            logger.info("Chroma metadata migration started.")
            _migrate_retrieval_metadata(_collection)
            _retrieval_metadata_migrated = True
            logger.info(
                "Chroma metadata migration finished duration_ms=%.2f",
                (time.perf_counter() - migration_started) * 1000,
            )

    return _collection

# Migrate existing chunks in the collection to ensure they have a retrieval_enabled flag.
def _migrate_retrieval_metadata(collection):
    """Treat existing chunks without a flag as enabled."""
    offset = 0
    batch_size = 1000

    while True:
        result = collection.get(
            limit=batch_size,
            offset=offset,
            include=["metadatas"],
        )

        ids = result.get("ids", [])
        metadatas = result.get("metadatas") or []

        if not ids:
            break

        update_ids = [] 
        update_metadatas = []

        for chunk_id, metadata in zip(ids, metadatas):
            metadata = dict(metadata or {})

            if "retrieval_enabled" not in metadata:
                metadata["retrieval_enabled"] = True
                update_ids.append(chunk_id)
                update_metadatas.append(metadata)

        if update_ids:
            collection.update(
                ids=update_ids,
                metadatas=update_metadatas,
            )

        offset += len(ids)

# Generate a unique ID for a chunk based on its document ID, index, and text.
def _chunk_id(document_id: str, index: int, text: str) -> str:
    """Deterministic chunk ID: ``<document_id>_<index>_<hash of id, index and text>``."""
    digest = hashlib.sha256(
        f"{document_id}:{index}:{text}".encode()
    ).hexdigest()[:20]

    return f"{document_id}_{index}_{digest}"

def _document_title(filename: str) -> str:
    """A readable title from a file name: ``week_3-pharmacogenomics.pdf`` -> ``week 3 pharmacogenomics``."""
    return " ".join(re.split(r"[_\-\s]+", Path(filename).stem)).strip()


def _vectors(raw) -> list[list[float]]:
    """Plain float lists from whatever Chroma returned (numpy arrays or lists, maybe None)."""
    return [] if raw is None else [[float(v) for v in vector] for vector in raw]


def _embed_reusing(texts: list[str], known: dict[str, list[float]]) -> list[list[float]]:
    """One vector per text: reused from ``known`` when the exact text was embedded before,
    else embedded once per distinct text (identical texts never cost two embeddings).

    ``known`` comes from this document's records in the same collection, so the embedding
    model and dimension are the ones the vectors were made with. New vectors are added to
    ``known`` for the batches that follow.
    """
    missing = list(dict.fromkeys(text for text in texts if text not in known))
    if missing:
        known.update(zip(missing, embed_texts(missing, task_type="RETRIEVAL_DOCUMENT")))
    api_usage.note("embeddings_reused", len(texts) - len(missing))
    return [known[text] for text in texts]


def _embedding_text(filename: str, heading: str, text: str) -> str:
    """Contextual text that is embedded for a chunk (the stored text stays plain)."""
    lines = [f"Document: {_document_title(filename)}"]
    if heading:
        lines.append(f"Section: {heading}")
    return "\n".join(lines) + "\n\n" + text

# Visibility stored on every chunk. Personal (student-owned) uploads were removed, so
# course-wide documents are the only kind that can be indexed or retrieved.
COURSE_VISIBILITY = "course"

# Index a document in the vector store.
def index_document(
    document_id: str,
    filename: str,
    course_id: int,
    owner_id: int,
    chunks: list[dict],
    retrieval_enabled: Optional[bool] = None,
    *,
    should_stop: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> int:
    """Embed and store a document's chunks, replacing any previous version; return the count.

    Raises DocumentCourseConflictError if ``document_id`` already belongs to a
    different course. ``retrieval_enabled=None`` keeps the previous flag (or
    True for a new document). If embedding or storage fails part-way, the
    partially written chunks are removed before the error is re-raised.

    ``should_stop`` is checked before each embedding batch; when it returns
    True the written chunks are removed and IndexCancelled is raised.
    ``on_progress(done, total)`` is called after each stored batch.
    """
    collection = get_collection()
    document_filter = {"document_id": str(document_id)}
    existing = collection.get(
        where=document_filter,
        limit=1,
        include=["metadatas"],
    )
    existing_metadatas = existing.get("metadatas") or []
    if existing_metadatas:
        existing_course_id = existing_metadatas[0].get("course_id")
        if existing_course_id != int(course_id):
            raise DocumentCourseConflictError(
                f"Document '{document_id}' belongs to another course."
            )

    where = {
        "$and": [
            document_filter,
            {"course_id": int(course_id)},
        ]
    }

    if retrieval_enabled is None:
        retrieval_enabled = (
            bool(existing_metadatas[0].get("retrieval_enabled", True))
            if existing_metadatas
            else True
        )

    # Embeddings of chunks whose embedded text is unchanged are reused (same collection,
    # so the same embedding model and dimension); a reindex only pays for what changed.
    old = collection.get(where=where, include=["documents", "metadatas", "embeddings"])
    known: dict[str, list[float]] = {}
    for text, metadata, vector in zip(old.get("documents") or [], old.get("metadatas") or [],
                                      _vectors(old.get("embeddings"))):
        known[_embedding_text(str((metadata or {}).get("filename", "")),
                              str((metadata or {}).get("heading", "")), text or "")] = vector

    collection.delete(where=where)

    total = 0

    try:
        # Match the embedding provider's 100-input request batch to avoid
        # paying a full network round-trip for multiple small Chroma writes.
        for offset in range(0, len(chunks), 100):
            if should_stop is not None and should_stop():
                raise IndexCancelled()
            batch = chunks[offset:offset + 100]
            vectors = _embed_reusing(
                [_embedding_text(filename, chunk.get("heading") or "", chunk["text"]) for chunk in batch],
                known,
            )

            ids = []
            metadatas = []

            for i, chunk in enumerate(batch, offset):
                ids.append(
                    _chunk_id(document_id, i, chunk["text"])
                )

                metadatas.append({
                    "document_id": str(document_id),
                    "filename": filename[:255],
                    "course_id": int(course_id),
                    "owner_id": int(owner_id),
                    "visibility": COURSE_VISIBILITY,
                    "retrieval_enabled": bool(retrieval_enabled),
                    "page": (
                        int(chunk["page"])
                        if chunk.get("page")
                        else -1
                    ),
                    "heading": str(chunk.get("heading") or "")[:200],
                    "chunk_index": int(chunk.get("chunk_index", i)),
                })

            collection.add(
                ids=ids,
                documents=[chunk["text"] for chunk in batch],
                embeddings=vectors,
                metadatas=metadatas,
            )

            total += len(batch)
            if on_progress is not None:
                on_progress(total, len(chunks))
    except Exception:
        collection.delete(where=where)
        raise
    finally:
        keyword_index.invalidate_course(course_id)

    return total

# Update the retrieval status of a document's chunks.
def set_document_retrieval(
    document_id: str,
    course_id: int,
    enabled: bool,
) -> int:
    """Enable or disable retrieval for every chunk of a document."""
    collection = get_collection()

    result = collection.get(
        where={
            "$and": [
                {"document_id": str(document_id)},
                {"course_id": int(course_id)},
            ]
        },
        include=["metadatas"],
    )

    ids = result.get("ids", [])
    metadatas = result.get("metadatas") or []

    # Update in slices: Chroma rejects a single write above its max batch size.
    step = 1000
    for start in range(0, len(ids), step):
        collection.update(
            ids=ids[start:start + step],
            metadatas=[
                {**dict(m or {}), "retrieval_enabled": bool(enabled)}
                for m in metadatas[start:start + step]
            ],
        )
    _set_image_retrieval(document_id, course_id, enabled)
    keyword_index.invalidate_course(course_id)

    return len(ids)

def document_course(document_id: str) -> int | None:
    """The course that owns a document's chunks, or None when nothing is indexed for it."""
    found = get_collection().get(where={"document_id": str(document_id)}, limit=1,
                                 include=["metadatas"])
    metadatas = found.get("metadatas") or []
    course = (metadatas[0] or {}).get("course_id") if metadatas else None
    return int(course) if course is not None else None

# Get the retrieval status of a document's chunks.
def get_document_retrieval_status(document_id: str) -> dict:
    """Report how many chunks of a document are searchable (for verification)."""
    collection = get_collection()

    result = collection.get(
        where={"document_id": str(document_id)},
        include=["metadatas"],
    )

    metadatas = result.get("metadatas") or []
    enabled = sum(1 for m in metadatas if (m or {}).get("retrieval_enabled", True))

    return {
        "total_chunks": len(metadatas),
        "enabled_chunks": enabled,
        "disabled_chunks": len(metadatas) - enabled,
    }

# Generate a report of all documents in the vector store and their retrieval status.
def get_retrieval_report() -> list[dict]:
    """List every document in ChromaDB with its searchable chunk counts.

    Compare this with Moodle's local_ragassistant_documents table to find
    vectors that are still enabled but not managed (or mismatched) in Moodle.
    """
    collection = get_collection()
    docs: dict[str, dict] = {}
    offset = 0

    while True:
        result = collection.get(limit=1000, offset=offset, include=["metadatas"])
        ids = result.get("ids", [])

        if not ids:
            break

        for metadata in result.get("metadatas") or []:
            metadata = metadata or {}
            doc_id = str(metadata.get("document_id", "?"))
            entry = docs.setdefault(doc_id, {
                "document_id": doc_id,
                "filename": metadata.get("filename"),
                "course_id": metadata.get("course_id"),
                "visibility": metadata.get("visibility"),
                "total_chunks": 0,
                "enabled_chunks": 0,
            })
            entry["total_chunks"] += 1
            if metadata.get("retrieval_enabled", True):
                entry["enabled_chunks"] += 1

        offset += len(ids)
    return sorted(
        docs.values(),
        key=lambda d: (
            d["course_id"] if isinstance(d["course_id"], int) else 0,
            int(d["document_id"]) if d["document_id"].isdigit() else 10**9,
        ),
    )

# Delete every vector belonging to a document.
def delete_document(document_id: str, course_id: int) -> int:
    """Delete every vector belonging to a document."""
    collection = get_collection()

    found = collection.get(
        where={
            "$and": [
                {"document_id": str(document_id)},
                {"course_id": int(course_id)},
            ]
        },
        include=[],
    )

    ids = found.get("ids", [])

    if ids:
        collection.delete(ids=ids)
    delete_image_records(document_id, course_id)
    keyword_index.invalidate_course(course_id)

    return len(ids)

# Search only enabled chunks the user is allowed to access.
def search_course(
    question: str,
    course_id: int,
    include_course_documents: bool,
    top_k: int,
) -> list[dict]:
    """Search only enabled chunks the user is allowed to access.

    Returns up to ``top_k`` (max 20) rows ``{"chunk_id", "text", "metadata",
    "distance"}``, nearest first; ``distance`` is cosine distance (lower is closer).
    """
    # Course documents are the only retrievable kind. When the caller excludes
    # them there is nothing the user may search, so do not query at all.
    if not include_course_documents:
        return []

    collection = get_collection()

    # Chunks indexed as "personal" before student uploads were removed fail the
    # visibility clause, so they can never be returned to anyone.
    where = {
        "$and": [
            {"course_id": int(course_id)},
            {"retrieval_enabled": True},
            {"visibility": COURSE_VISIBILITY},
        ]
    }

    embedding_started = time.perf_counter()
    embedding = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    logger.info(
        "Retrieval query embedding finished provider=%s model=%s duration_ms=%.2f",
        get_settings().embedding_provider,
        get_settings().resolved_embedding_model,
        (time.perf_counter() - embedding_started) * 1000,
    )

    query_started = time.perf_counter()
    result = collection.query(
        query_embeddings=[embedding],
        n_results=max(1, min(top_k, 20)),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    logger.info(
        "Retrieval query finished course=%s results=%s duration_ms=%.2f",
        course_id, len(result["ids"][0]), (time.perf_counter() - query_started) * 1000,
    )

    rows = []

    for chunk_id, document, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        rows.append({
            "chunk_id": chunk_id,
            "text": document,
            "metadata": metadata or {},
            "distance": distance,
        })

    return rows


# --------------------------------------------------------------------------- hybrid retrieval
# Reciprocal rank fusion constant (the usual 60): fuses ranked lists without
# having to make BM25 scores and cosine distances comparable.
RRF_K = 60
# Two chunks whose word sets overlap at least this much are duplicates (e.g. the
# same file uploaded twice, or repeated slide headers); only the better one is kept.
DUPLICATE_JACCARD = 0.8
MAX_QUERIES = 3
MAX_CANDIDATES = 50


def _course_where(course_id: int, *extra: dict) -> dict:
    """The access filter every retrieval read uses, plus optional extra clauses."""
    return {"$and": [
        {"course_id": int(course_id)},
        {"retrieval_enabled": True},
        {"visibility": COURSE_VISIBILITY},
        *extra,
    ]}


def _cosine_distance(a, b) -> float:
    """Cosine distance (1 - cosine similarity), the metric of the Chroma collection."""
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b):
        x, y = float(x), float(y)
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if not norm_a or not norm_b:
        return 1.0
    return 1.0 - dot / math.sqrt(norm_a * norm_b)


def _keyword_text(document: str, metadata: dict) -> str:
    """What BM25 indexes: file title, heading and chunk text."""
    return " ".join(filter(None, (
        _document_title(str(metadata.get("filename", ""))), str(metadata.get("heading", "")), document,
    )))


def _load_course_corpus(collection, course_id: int) -> tuple[list[str], list[str]]:
    """All searchable chunks of a course, for the keyword index (paged reads)."""
    ids: list[str] = []
    texts: list[str] = []
    offset = 0
    while True:
        result = collection.get(where=_course_where(course_id), limit=2000, offset=offset,
                                include=["documents", "metadatas"])
        batch = result.get("ids", [])
        if not batch:
            break
        for chunk_id, document, metadata in zip(batch, result.get("documents") or [],
                                                result.get("metadatas") or []):
            ids.append(chunk_id)
            texts.append(_keyword_text(document or "", metadata or {}))
        offset += len(batch)
    return ids, texts


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def hybrid_search(
    queries: list[str],
    course_id: int,
    include_course_documents: bool,
    top_k: int,
) -> list[dict]:
    """Dense + BM25 search over the user's course, fused with reciprocal rank fusion.

    Each of up to 3 queries (the search query plus sub-queries) runs a dense and
    a keyword search for a candidate pool of ``max(RETRIEVAL_CANDIDATES, 2*top_k)``
    (at most 50). Results are fused, near-duplicates are dropped, and every
    candidate gets ``distance`` = its smallest cosine distance to any query, so
    the relevance threshold applies to keyword hits too. Returns the pool,
    best first; the caller narrows it to ``top_k``.

    Rows are ``{"chunk_id", "text", "metadata", "distance", "score"}``. Every row
    is read from Chroma with the course/retrieval/visibility filter: keyword
    ranking alone never makes a chunk visible.
    """
    if not include_course_documents:
        return []
    queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))[:MAX_QUERIES]
    if not queries:
        return []
    settings = get_settings()
    pool = max(1, min(MAX_CANDIDATES, max(settings.retrieval_candidates, 2 * top_k)))
    collection = get_collection()
    where = _course_where(course_id)

    started = time.perf_counter()
    query_vectors = embed_texts(queries, task_type="RETRIEVAL_QUERY")
    keyword = keyword_index.get_course_index(
        settings.embedding_identity, course_id,
        lambda: _load_course_corpus(collection, course_id),
    )

    scores: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for query, vector in zip(queries, query_vectors):
        result = collection.query(query_embeddings=[vector], n_results=pool, where=where,
                                  include=["documents", "metadatas", "embeddings"])
        dense_ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        embeddings = result["embeddings"][0] if result.get("embeddings") is not None else []
        for rank, chunk_id in enumerate(dense_ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            if chunk_id not in rows:
                rows[chunk_id] = {"chunk_id": chunk_id, "text": documents[rank - 1],
                                  "metadata": metadatas[rank - 1] or {},
                                  "embedding": embeddings[rank - 1]}
        for rank, (chunk_id, _) in enumerate(keyword.search(query, pool), 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)

    ranked = sorted(scores, key=scores.get, reverse=True)[:pool]
    missing = [chunk_id for chunk_id in ranked if chunk_id not in rows]
    if missing:
        # Keyword-only hits: re-read with the access filter (drops anything stale).
        fetched = collection.get(ids=missing, where=where,
                                 include=["documents", "metadatas", "embeddings"])
        for i, chunk_id in enumerate(fetched.get("ids", [])):
            rows[chunk_id] = {"chunk_id": chunk_id, "text": fetched["documents"][i],
                              "metadata": fetched["metadatas"][i] or {},
                              "embedding": fetched["embeddings"][i]}

    results: list[dict] = []
    kept_words: list[set[str]] = []
    for chunk_id in ranked:
        row = rows.get(chunk_id)
        if row is None:
            continue
        words = _word_set(row["text"])
        if any(words and len(words & other) / len(words | other) >= DUPLICATE_JACCARD
               for other in kept_words):
            continue
        kept_words.append(words)
        embedding = row.pop("embedding")
        row["distance"] = (min(_cosine_distance(vector, embedding) for vector in query_vectors)
                           if embedding is not None and len(embedding) else None)
        row["score"] = scores[chunk_id]
        results.append(row)
    logger.info(
        "Hybrid retrieval finished course=%s queries=%s candidates=%s keyword_hits=%s duration_ms=%.2f",
        course_id, len(queries), len(results), len(missing),
        (time.perf_counter() - started) * 1000,
    )
    return results


def merge_chunk_texts(first: str, second: str) -> str:
    """Join consecutive chunks, dropping the sentence overlap they share."""
    longest = min(len(first), len(second), 1000)
    for size in range(longest, 9, -1):
        # Only a whole-word overlap counts, so a coincidental suffix is not merged.
        at_boundary = size == len(first) or first[-size - 1].isspace()
        if at_boundary and first.endswith(second[:size]):
            return first + second[size:]
    return first + "\n" + second


def _chunk_index(row: dict) -> int | None:
    value = row["metadata"].get("chunk_index")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _fetch_chunks(course_id: int, document_id: str, *extra: dict) -> list[dict]:
    """Searchable chunks of one document (access filter applied), in document order."""
    result = get_collection().get(
        where=_course_where(course_id, {"document_id": str(document_id)}, *extra),
        include=["documents", "metadatas"],
    )
    rows = [{"chunk_id": chunk_id, "text": document, "metadata": metadata or {}}
            for chunk_id, document, metadata in zip(result.get("ids", []),
                                                    result.get("documents") or [],
                                                    result.get("metadatas") or [])]
    rows = [row for row in rows if _chunk_index(row) is not None]
    return sorted(rows, key=_chunk_index)


def expand_with_neighbours(matches: list[dict], course_id: int, neighbour_hits: int) -> list[dict]:
    """Merge each hit with its adjacent chunks so the model sees whole explanations.

    The top ``neighbour_hits`` hits also pull in chunk ``index-1`` and ``index+1``
    of the same document; hits that are adjacent to each other are merged into
    one passage. A passage keeps the metadata, citation page and score of its
    best-ranked hit; ``chunk_count``, ``chunk_range`` (first, last index) and
    ``chunk_ends`` (index -> end offset in the text) describe what it contains.
    Chunks indexed before ``chunk_index`` existed are left as is.

    Topic boundaries are kept: a chunk is never merged with a neighbour under a
    different heading (e.g. the "Crossover" slide with the next "Mutation"
    slide), so a passage, and the figures found through it, stays on one topic.
    Chunks without headings (plain text, untitled pages) merge as before.
    """
    wanted: dict[str, set[int]] = {}
    for position, match in enumerate(matches):
        index = _chunk_index(match)
        if index is None:
            continue
        document_id = str(match["metadata"].get("document_id"))
        indexes = wanted.setdefault(document_id, set())
        indexes.add(index)
        if position < neighbour_hits:
            indexes.update({index - 1, index + 1})
    if not wanted:
        return matches

    texts: dict[tuple[str, int], str] = {}
    headings: dict[tuple[str, int], str] = {}
    for document_id, indexes in wanted.items():
        needed = sorted(i for i in indexes if i >= 0)
        for row in _fetch_chunks(course_id, document_id, {"chunk_index": {"$in": needed}}):
            key = (document_id, _chunk_index(row))
            texts[key] = row["text"]
            headings[key] = str(row["metadata"].get("heading") or "").strip()

    def same_topic(document_id: str, before: int, after: int) -> bool:
        # Unheaded chunks merge as before; two different headings never do.
        first, second = headings[(document_id, before)], headings[(document_id, after)]
        return not first or not second or first == second

    runs: dict[tuple[str, int], tuple[int, ...]] = {}
    for document_id in wanted:
        present = sorted(i for (doc, i) in texts if doc == document_id)
        run: list[int] = []
        for index in present + [None]:
            if run and (index is None or index != run[-1] + 1
                        or not same_topic(document_id, run[-1], index)):
                for member in run:
                    runs[(document_id, member)] = tuple(run)
                run = []
            if index is not None:
                run.append(index)

    expanded: list[dict] = []
    emitted: set[tuple[str, tuple[int, ...]]] = set()
    for match in matches:
        index = _chunk_index(match)
        document_id = str(match["metadata"].get("document_id"))
        run = runs.get((document_id, index)) if index is not None else None
        if run is None:
            expanded.append(match)
            continue
        if (document_id, run) in emitted:
            continue                     # already merged into a better-ranked passage
        emitted.add((document_id, run))
        text = texts[(document_id, run[0])]
        ends = {run[0]: len(text)}             # where each chunk ends in the merged text
        for member in run[1:]:
            text = merge_chunk_texts(text, texts[(document_id, member)])
            ends[member] = len(text)
        expanded.append({**match, "text": text, "chunk_count": len(run),
                         "chunk_range": (run[0], run[-1]), "chunk_ends": ends})
    return expanded


def document_visible(course_id: int, document_id: str) -> bool:
    """True if the document has searchable chunks in this course (the retrieval access filter)."""
    found = get_collection().get(where=_course_where(course_id, {"document_id": str(document_id)}),
                                 limit=1, include=[])
    return bool(found.get("ids"))


def ordered_document_chunks(document_id: str, course_id: int,
                            heading: str | None = None) -> list[dict]:
    """A document's searchable chunks in reading order, optionally one heading only.

    Used by /notes to read a whole document or section.
    """
    extra = ({"heading": heading},) if heading else ()
    return _fetch_chunks(course_id, document_id, *extra)


def document_chunks_at(document_id: str, course_id: int, indexes: list[int]) -> list[dict]:
    """Chunks ``indexes`` of one searchable document, in reading order (access filter applied)."""
    wanted = sorted({int(i) for i in indexes if isinstance(i, int) and i >= 0})
    if not wanted:
        return []
    return _fetch_chunks(course_id, document_id, {"chunk_index": {"$in": wanted}})


def _natural_key(text: str) -> list:
    """Sort key that orders "Lecture 2" before "Lecture 10"."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text.casefold())]


def course_documents(course_id: int) -> list[dict]:
    """The course's searchable documents with their headings in reading order (for /notes).

    Read with the course/retrieval/visibility filter, so only documents this
    request may retrieve are listed. Rows: ``document_id``, ``filename``,
    ``headings`` (distinct, in chunk order), ``chunks`` and ``chars``, ordered
    by filename (numbers compared as numbers).
    """
    collection = get_collection()
    documents: dict[str, dict] = {}
    offset = 0
    while True:
        result = collection.get(where=_course_where(course_id), limit=2000, offset=offset,
                                include=["documents", "metadatas"])
        batch = result.get("ids", [])
        if not batch:
            break
        for text, metadata in zip(result.get("documents") or [], result.get("metadatas") or []):
            metadata = metadata or {}
            document_id = str(metadata.get("document_id", ""))
            entry = documents.setdefault(document_id, {
                "document_id": document_id, "filename": str(metadata.get("filename", "")),
                "positions": {}, "chunks": 0, "chars": 0})
            entry["chunks"] += 1
            entry["chars"] += len(text or "")
            heading = str(metadata.get("heading") or "").strip()
            if heading:
                index = _chunk_index({"metadata": metadata})
                position = index if index is not None else 10 ** 9
                entry["positions"][heading] = min(entry["positions"].get(heading, position), position)
        offset += len(batch)
    rows = []
    for entry in documents.values():
        positions = entry.pop("positions")
        rows.append({**entry, "headings": sorted(positions, key=positions.get)})
    return sorted(rows, key=lambda row: (_natural_key(row["filename"]), row["document_id"]))


def chunk_embeddings(course_id: int, chunk_ids: list[str]) -> dict[str, list[float]]:
    """Stored vectors of searchable chunks by id (others are silently absent)."""
    ids = list(dict.fromkeys(str(i) for i in chunk_ids if i))
    if not ids:
        return {}
    found = get_collection().get(ids=ids, where=_course_where(course_id), include=["embeddings"])
    return {chunk_id: list(vector) for chunk_id, vector
            in zip(found.get("ids", []), _vectors(found.get("embeddings")))
            if vector is not None and len(vector)}


# --------------------------------------------------------------------------- image index
# Images from course documents are searchable on their own (see image_descriptions
# for what is indexed). They live in a second collection of the same Chroma
# database and embedding space, so text retrieval never sees an image record and
# image candidates have their own identity and scores. Every image record carries
# the same access metadata as the document's chunks (course, owner, visibility,
# retrieval flag); deleting a document or toggling its retrieval updates both.

_open_text_collection = get_collection     # bound here, so a patched get_collection is not used


def get_image_collection():
    """The image collection paired with the active text collection (same embedding identity)."""
    global _image_collection
    _open_text_collection()                  # opens the client / switches identity first
    with _lock:
        if _image_collection is None:
            name = f"{(_collection_name or 'ragassistant')[:58]}_img"
            _image_collection = _client.get_or_create_collection(
                name=name, metadata={"hnsw:space": "cosine", "kind": "document_images"})
        return _image_collection


def _app_collections() -> list:
    """Every text and image collection this app created, under any embedding identity.

    Collections are named ``<chroma_collection[:25]>_<provider>_<model>_<hash>`` (image
    collections add ``_img``); older ones keep the names of the identity they were made for.
    Collections of other applications sharing the Chroma path are never returned.
    """
    _open_text_collection()                  # opens the client
    prefix = get_settings().chroma_collection[:25]
    found = []
    for item in _client.list_collections():
        name = item if isinstance(item, str) else item.name
        if name == prefix or name.startswith(prefix + "_"):
            found.append(_client.get_collection(name) if isinstance(item, str) else item)
    return found


def course_document_ids(course_id: int) -> set[str]:
    """Document ids with chunks or image records of this course, in any collection."""
    ids: set[str] = set()
    for collection in _app_collections():
        found = collection.get(where={"course_id": int(course_id)}, include=["metadatas"])
        ids.update(str(m["document_id"]) for m in found.get("metadatas") or [] if m and m.get("document_id"))
    return ids


def delete_course(course_id: int) -> dict:
    """Delete every chunk and image record of a course from every collection.

    Matches on ``course_id`` only, so chunks of documents Moodle no longer knows
    go too. Returns ``chunks`` (text), ``image_records`` and ``document_ids``.
    """
    chunks = image_records = 0
    document_ids: set[str] = set()
    for collection in _app_collections():
        found = collection.get(where={"course_id": int(course_id)}, include=["metadatas"])
        ids = found.get("ids", [])
        if not ids:
            continue
        document_ids.update(str(m["document_id"]) for m in found.get("metadatas") or []
                            if m and m.get("document_id"))
        collection.delete(ids=ids)
        if collection.name.endswith("_img"):
            image_records += len(ids)
        else:
            chunks += len(ids)
    keyword_index.invalidate_course(course_id)
    return {"chunks": chunks, "image_records": image_records, "document_ids": document_ids}


def _image_where(document_id: str, course_id: int) -> dict:
    return {"$and": [{"document_id": str(document_id)}, {"course_id": int(course_id)}]}


def delete_image_records(document_id: str, course_id: int) -> int:
    """Remove a document's image records from the image index; return how many."""
    collection = get_image_collection()
    found = collection.get(where=_image_where(document_id, course_id), include=[])
    ids = found.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def _set_image_retrieval(document_id: str, course_id: int, enabled: bool) -> None:
    collection = get_image_collection()
    found = collection.get(where=_image_where(document_id, course_id), include=["metadatas"])
    ids = found.get("ids", [])
    if ids:
        collection.update(ids=ids, metadatas=[{**dict(m or {}), "retrieval_enabled": bool(enabled)}
                                              for m in found.get("metadatas") or []])


def index_image_records(document_id: str, filename: str, course_id: int, owner_id: int,
                        records: list[dict], retrieval_enabled: bool | None = None) -> int:
    """Replace a document's image records; return how many were stored.

    ``records``: ``{"image_id", "text" (embedded), "keywords" (keyword search
    text), "page", "heading", "classification", "image_type"}``. The access
    metadata copies the document's chunks: ``retrieval_enabled=None`` reads the
    flag from the chunks (True when there are none).
    """
    collection = get_image_collection()
    if retrieval_enabled is None:
        chunk = get_collection().get(where=_image_where(document_id, course_id), limit=1,
                                     include=["metadatas"])
        metadatas = chunk.get("metadatas") or []
        retrieval_enabled = bool((metadatas[0] or {}).get("retrieval_enabled", True)) if metadatas else True
    old = collection.get(where=_image_where(document_id, course_id), include=["documents", "embeddings"])
    known = dict(zip(old.get("documents") or [], _vectors(old.get("embeddings"))))
    delete_image_records(document_id, course_id)
    if not records:
        keyword_index.invalidate_course(course_id)
        return 0
    try:
        for offset in range(0, len(records), 100):
            batch = records[offset:offset + 100]
            vectors = _embed_reusing([record["text"] for record in batch], known)
            collection.add(
                ids=[f"img_{record['image_id']}" for record in batch],
                documents=[record["text"] for record in batch],
                embeddings=vectors,
                metadatas=[{
                    "document_id": str(document_id), "filename": filename[:255],
                    "course_id": int(course_id), "owner_id": int(owner_id),
                    "visibility": COURSE_VISIBILITY, "retrieval_enabled": bool(retrieval_enabled),
                    "image_id": record["image_id"],
                    "page": int(record["page"]) if record.get("page") else -1,
                    "heading": str(record.get("heading") or "")[:200],
                    "classification": str(record.get("classification") or "uncertain"),
                    "image_type": str(record.get("image_type") or "other"),
                    "keywords": str(record.get("keywords") or "")[:4000],
                } for record in batch],
            )
    except Exception:
        delete_image_records(document_id, course_id)
        raise
    finally:
        keyword_index.invalidate_course(course_id)
    return len(records)


def image_embeddings(course_id: int, image_ids: list[str]) -> dict[str, list[float]]:
    """Stored vectors of searchable image records by image id (same access filter as chunks)."""
    ids = list(dict.fromkeys(f"img_{i}" for i in image_ids if i))
    if not ids:
        return {}
    found = get_image_collection().get(ids=ids, where=_course_where(course_id),
                                       include=["embeddings"])
    return {record_id[len("img_"):]: list(vector) for record_id, vector
            in zip(found.get("ids", []), _vectors(found.get("embeddings")))
            if vector is not None and len(vector)}


def _load_image_corpus(collection, course_id: int) -> tuple[list[str], list[str]]:
    """All searchable image records of a course, for the image keyword index."""
    ids: list[str] = []
    texts: list[str] = []
    offset = 0
    while True:
        result = collection.get(where=_course_where(course_id), limit=2000, offset=offset,
                                include=["documents", "metadatas"])
        batch = result.get("ids", [])
        if not batch:
            break
        for record_id, document, metadata in zip(batch, result.get("documents") or [],
                                                 result.get("metadatas") or []):
            ids.append(record_id)
            texts.append(f"{document or ''} {(metadata or {}).get('keywords', '')}")
        offset += len(batch)
    return ids, texts


def search_images(queries: list[str], course_id: int, include_course_documents: bool,
                  top_k: int) -> list[dict]:
    """Dense + keyword search over the course's image records, fused with RRF.

    Rows: ``{"image_id", "document_id", "metadata", "distance", "score",
    "methods"}`` best first, where ``methods`` says which searches found it
    (``dense``, ``keyword``). Every row is read with the same course/retrieval/
    visibility filter as text retrieval.
    """
    if not include_course_documents:
        return []
    queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))[:MAX_QUERIES]
    if not queries:
        return []
    collection = get_image_collection()
    where = _course_where(course_id)
    pool = max(1, min(MAX_CANDIDATES, top_k * 3))
    vectors = embed_texts(queries, task_type="RETRIEVAL_QUERY")
    keyword = keyword_index.get_course_index(
        "images:" + get_settings().embedding_identity, course_id,
        lambda: _load_image_corpus(collection, course_id))
    scores: dict[str, float] = {}
    methods: dict[str, set[str]] = {}
    rows: dict[str, dict] = {}
    for query, vector in zip(queries, vectors):
        result = collection.query(query_embeddings=[vector], n_results=pool, where=where,
                                  include=["metadatas", "embeddings"])
        for rank, record_id in enumerate(result["ids"][0], 1):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (RRF_K + rank)
            methods.setdefault(record_id, set()).add("dense")
            rows.setdefault(record_id, {"metadata": result["metadatas"][0][rank - 1] or {},
                                        "embedding": result["embeddings"][0][rank - 1]})
        for rank, (record_id, _) in enumerate(keyword.search(query, pool), 1):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (RRF_K + rank)
            methods.setdefault(record_id, set()).add("keyword")
    missing = [record_id for record_id in scores if record_id not in rows]
    if missing:
        fetched = collection.get(ids=missing, where=where, include=["metadatas", "embeddings"])
        for i, record_id in enumerate(fetched.get("ids", [])):
            rows[record_id] = {"metadata": fetched["metadatas"][i] or {},
                               "embedding": fetched["embeddings"][i]}
    results = []
    for record_id in sorted(scores, key=scores.get, reverse=True):
        row = rows.get(record_id)
        if row is None:                      # keyword hit that no longer passes the filter
            continue
        embedding = row["embedding"]
        metadata = row["metadata"]
        results.append({
            "image_id": str(metadata.get("image_id", "")),
            "document_id": str(metadata.get("document_id", "")),
            "metadata": metadata,
            "distance": (min(_cosine_distance(v, embedding) for v in vectors)
                         if embedding is not None and len(embedding) else None),
            "score": scores[record_id],
            "methods": sorted(methods.get(record_id, ())),
        })
        if len(results) >= top_k:
            break
    return results
