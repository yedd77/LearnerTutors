"""/notes material: document selection by name/heading, merging with vector hits, batching,
figures close by vector, and the multi-page PDF. No real LLM or embedding calls."""
import io

import pymupdf
import pytest
from PIL import Image as PILImage

from app.pdf.study_sheet import SheetImage, render_study_sheet
from app.pdf.theme import DEFAULT_THEME
from app.schemas import SourceItem
from app.retrieval import retrieval, vector_store
from app.tools import notes_material
from app.tools import study_sheet as sheets
from app.tools.notes_material import NotesPlan, PlanDocument, Selection
from support.study_sheet import chat, sample_sheet, sheet_llm, stored_files  # noqa: F401 (fixture)


def index_chunks(document_id: str, filename: str, chunks: list[tuple[str, str]], *,
                 course_id: int = 1, page_per_chunk: bool = True) -> None:
    """Index ``(heading, text)`` chunks of one document, in order."""
    vector_store.index_document(document_id, filename, course_id, 10, [
        {"page": (i + 1) if page_per_chunk else 1, "heading": heading, "text": text,
         "chunk_index": i}
        for i, (heading, text) in enumerate(chunks)
    ])


def words(tag: str, n: int = 80) -> str:
    """Text that starts with the unique token ``<tag>start``, about ``n`` words long."""
    return " ".join([f"{tag}start"] + [f"{tag}{i % 7}" for i in range(n - 1)])


def sheet_prompt(stub, index: int = -1) -> str:
    assert stub.calls, "no study sheet was written"
    return stub.calls[index]["messages"][1]["content"]


# --------------------------------------------------------------------------- selection (unit)
def test_catalogue_lists_documents_in_course_order_with_their_sections():
    index_chunks("w10", "Week 10.pdf", [("Recursion", words("rec"))])
    index_chunks("w2", "Week 2.pdf", [("Loops", words("loop")), ("Arrays", words("arr"))])
    index_chunks("other", "Week 1.pdf", [("Secret", words("secret"))], course_id=2)
    documents = vector_store.course_documents(1)
    assert [d["filename"] for d in documents] == ["Week 2.pdf", "Week 10.pdf"]
    assert documents[0]["headings"] == ["Loops", "Arrays"] and documents[0]["chunks"] == 2
    text, refs = notes_material.catalogue_text(documents, 5000)
    assert "[D1] Week 2.pdf (2 chunks)" in text and "sections: Loops | Arrays" in text
    assert "Week 1.pdf" not in text and set(refs) == {"D1", "D2"}


def test_catalogue_respects_its_size_limit():
    docs = [{"document_id": f"d{i}", "filename": f"Lecture {i}.pdf", "chunks": 3,
             "headings": [f"Topic {i}.{j}" for j in range(30)]} for i in range(20)]
    text, refs = notes_material.catalogue_text(docs, 1000)
    assert len(text) <= 1000 and 0 < len(refs) < 20


def test_resolve_plan_keeps_only_listed_documents_and_real_headings():
    refs = {"D1": {"document_id": "a", "headings": ["Krebs cycle", "Glycolysis"]},
            "D2": {"document_id": "b", "headings": ["Osmosis"]}}
    plan = NotesPlan(scope="focused", documents=[
        PlanDocument(ref="D1", headings=["krebs  CYCLE", "Made up"]),
        PlanDocument(ref="D9"),                                  # not in the list
        PlanDocument(ref="D2", headings=["Not a heading"]),      # no real heading: dropped
        PlanDocument(ref="[d1]"),                                 # repeat
    ])
    assert notes_material.resolve_plan(plan, refs, 6) == [Selection("a", ("Krebs cycle",))]
    broad = NotesPlan(scope="broad", documents=[PlanDocument(ref="D2", headings=["Osmosis"]),
                                                PlanDocument(ref="D1")])
    assert notes_material.resolve_plan(broad, refs, 1) == [Selection("b")]


# --------------------------------------------------------------------------- gathering (unit)
def test_gather_merges_hits_and_sections_without_duplicates_in_document_order():
    index_chunks("bio", "Biology.pdf", [("Krebs cycle", words("krebs")), ("Krebs cycle", words("citrate")),
                                        ("Electron transport", words("electron"))])
    index_chunks("ann", "Annex.pdf", [("", words("annex"))])
    documents = vector_store.course_documents(1)
    hit = vector_store.ordered_document_chunks("bio", 1)[1]           # the second Krebs chunk
    annex = vector_store.ordered_document_chunks("ann", 1)[0]
    passages = notes_material.gather([{**annex, "distance": 0.2}, {**hit, "distance": 0.1}],
                                     [Selection("bio", ("Krebs cycle",))], "focused", 1, documents)
    texts = " ".join(p["text"] for p in passages)
    assert texts.count("krebsstart") == 1 and texts.count("citratestart") == 1   # hit not repeated
    assert "electronstart" not in texts                                     # other section left out
    names = [p["metadata"]["filename"] for p in passages]
    assert names == sorted(names, key=str.casefold)                         # Annex before Biology
    assert retrieval.chunk_count(passages) == 3


def test_gather_reads_only_the_request_course():
    index_chunks("c2", "Course2.pdf", [("", words("secret"))], course_id=2)
    assert notes_material.gather([], [Selection("c2")], "broad", 1, []) == []


def test_focused_request_reads_an_unsectioned_document_only_when_it_fits_one_batch(configure):
    configure(NOTES_BATCH_CHARS="1000", NOTES_MAX_BATCHES="4")
    index_chunks("big", "Big.pdf", [("", words(f"t{i}", 60)) for i in range(6)])
    documents = vector_store.course_documents(1)
    assert notes_material.gather([], [Selection("big")], "focused", 1, documents) == []
    broad = notes_material.gather([], [Selection("big")], "broad", 1, documents)
    assert retrieval.chunk_count(broad) == 6


def test_gather_cap_keeps_vector_hits_before_the_rest_of_a_broad_document(configure):
    configure(NOTES_BATCH_CHARS="1000", NOTES_MAX_BATCHES="1")
    index_chunks("big", "Big.pdf", [("", words(f"t{i}", 60)) for i in range(6)])
    documents = vector_store.course_documents(1)
    last = vector_store.ordered_document_chunks("big", 1)[-1]
    passages = notes_material.gather([{**last, "distance": 0.1}], [Selection("big")], "broad", 1,
                                     documents)
    texts = " ".join(p["text"] for p in passages)
    assert "t5start" in texts                               # the hit survived the cut
    assert sum(len(p["text"]) for p in passages) <= 1000


def test_batches_never_split_a_passage_and_keep_order():
    passages = [{"text": "x" * n} for n in (400, 400, 400, 1200, 100)]
    groups = notes_material.batches(passages, 1000)
    assert [[len(p["text"]) for p in g] for g in groups] == [[400, 400], [400], [1200], [100]]


# --------------------------------------------------------------------------- through /chat
def test_name_and_heading_selection_finds_material_the_vector_search_misses(client, auth, sheet_llm,
                                                                          configure):
    configure(RETRIEVAL_MAX_DISTANCE="0.5")         # the vector search finds nothing close
    index_chunks("ch3", "Chapter_03.pdf", [("Glycolysis", words(f"gly{i}")) for i in range(4)])
    index_chunks("misc", "Misc.pdf", [("Other", words("misc"))])
    index_chunks("c2", "Chapter_03_other.pdf", [("Glycolysis", words("secret"))], course_id=2)
    sheet_llm.plan = NotesPlan(scope="broad", documents=[PlanDocument(ref="D1")])
    body = chat(client, auth, "/notes chapter three")
    assert "download" in body, body["answer"]
    [plan_call] = sheet_llm.plan_calls
    catalogue = plan_call["messages"][1]["content"]
    assert "[D1] Chapter_03.pdf" in catalogue and "Glycolysis" in catalogue
    assert "Chapter_03_other.pdf" not in catalogue and "secret" not in catalogue
    prompt = sheet_prompt(sheet_llm)
    positions = [prompt.index(f"gly{i}start") for i in range(4)]
    assert positions == sorted(positions)                    # whole document, in order
    assert "Cover every major topic" in prompt               # broad length guidance
    assert "miscstart" not in prompt and "secret" not in prompt


def test_vector_hits_from_other_sections_are_kept_next_to_the_picked_section(client, auth,
                                                                             sheet_llm):
    index_chunks("lec", "Lecture notes.pdf",
                 [("Krebs cycle", words("krebs")), ("Electron transport", words("electron")),
                  ("Electron transport", words("proton"))])
    sheet_llm.plan = NotesPlan(scope="focused",
                               documents=[PlanDocument(ref="D1", headings=["Krebs cycle"])])
    chat(client, auth, "/notes lecture notes")        # every chunk is a close vector hit here
    prompt = sheet_prompt(sheet_llm)
    assert prompt.count("krebsstart") == 1 and prompt.count("electronstart") == 1
    assert prompt.index("krebsstart") < prompt.index("electronstart")   # document order


def test_focused_request_reads_only_the_matching_section(client, auth, sheet_llm, configure):
    configure(RETRIEVAL_MAX_DISTANCE="0.5")
    index_chunks("lec", "Lecture notes.pdf",
                 [("Krebs cycle", words("krebs")), ("Krebs cycle", words("citrate")),
                  ("Krebs cycle", words("oxalo")),
                  ("Electron transport", words("electron")), ("Electron transport", words("proton"))])
    sheet_llm.plan = NotesPlan(scope="focused",
                               documents=[PlanDocument(ref="D1", headings=["krebs cycle"])])
    chat(client, auth, "/notes the citric acid cycle")
    prompt = sheet_prompt(sheet_llm)
    assert "krebsstart" in prompt and "citratestart" in prompt
    assert "electronstart" not in prompt and "protonstart" not in prompt
    assert "section: Krebs cycle" in prompt
    assert "this is a focused topic" in prompt                # focused length guidance


def test_long_material_is_written_in_batches_and_combined(client, auth, sheet_llm, configure):
    configure(NOTES_BATCH_CHARS="1000")
    index_chunks("big", "Course.pdf", [(f"Topic {i}", words(f"t{i}", 60)) for i in range(6)])
    sheet_llm.plan = NotesPlan(scope="broad", documents=[PlanDocument(ref="D1")])
    body = chat(client, auth, "/notes the whole course")
    assert body["download"]["file_id"]
    prompts = [call["messages"][1]["content"] for call in sheet_llm.calls]
    parts = [p for p in prompts if "This is part " in p]
    assert 2 <= len(parts) <= 4 and "part 1 of" in parts[0]
    assert "Partial revision notes" in prompts[-1] and len(prompts) == len(parts) + 1
    assert "t0start" in parts[0] and "t0start" not in parts[-1]   # each batch has its own material


def test_failed_selection_falls_back_to_the_vector_hits(client, auth, sheet_llm):
    from support.study_sheet import material, TOPIC
    material(5)
    sheet_llm.plan_error = RuntimeError("provider down")
    body = chat(client, auth, f"/notes {TOPIC}")
    assert body["download"]["file_id"] and len(sheet_llm.plan_calls) == 1
    assert "Biology_0.pdf" in sheet_prompt(sheet_llm)


def test_nothing_in_the_course_is_still_the_no_context_reply(client, auth, sheet_llm):
    body = chat(client, auth, "/notes anything at all")
    assert body["answer"] == retrieval.NO_CONTEXT_ANSWER
    assert sheet_llm.calls == [] and sheet_llm.plan_calls == [] and stored_files() == []


def test_selection_is_skipped_when_switched_off(client, auth, sheet_llm, configure):
    configure(NOTES_DOCUMENT_SELECTION="false", RETRIEVAL_MAX_DISTANCE="0.5")
    index_chunks("ch3", "Chapter_03.pdf", [("Glycolysis", words(f"gly{i}")) for i in range(4)])
    body = chat(client, auth, "/notes chapter three")
    # Off: the previous behaviour, so a search with nothing close is the no-context reply.
    assert sheet_llm.plan_calls == [] and body["answer"] == retrieval.NO_CONTEXT_ANSWER


# --------------------------------------------------------------------------- figures
def test_figures_close_by_vector_are_offered_and_tied_to_their_nearest_passage(monkeypatch,
                                                                               configure):
    configure(NOTES_FIGURE_MAX_DISTANCE="0.7")
    passages = [{"chunk_id": "a", "chunk_ids": ["a"], "text": "x", "metadata": {}},
                {"chunk_id": "b", "chunk_ids": ["b", "c"], "text": "y", "metadata": {}}]
    entry = {"page": 2, "heading": "Cycle", "description": "A cycle diagram", "caption": ""}
    candidates = [{"image_id": i, "document_id": "d", "filename": "f.pdf", "entry": entry}
                  for i in ("near", "far", "missing")]
    monkeypatch.setattr(notes_material.figure_relevance, "gather_candidates",
                        lambda *args, **kwargs: candidates)
    monkeypatch.setattr(vector_store, "image_embeddings",
                        lambda course_id, ids: {"near": [0.1, 1.0], "far": [-1.0, -1.0]})
    monkeypatch.setattr(vector_store, "chunk_embeddings",
                        lambda course_id, ids: {"a": [1.0, 0.0], "c": [0.0, 1.0]})
    figures = notes_material.select_figures(passages, ["q"], 1, True)
    assert [f["image_id"] for f in figures] == ["near"]           # far is beyond 0.70
    assert figures[0]["marker"] == "IMG1" and figures[0]["passage"] == 1
    context = notes_material.batch_context(passages[1:], 1, figures)
    assert "[IMG1]" in context and "Belongs with: [S1]" in context


def test_only_offered_figure_markers_are_placed():
    offered = [{"marker": "IMG1", "image_id": "i1", "document_id": "d", "label": "Cycle"}]
    sheet = sample_sheet(figures=[{"marker": "[img1]", "section": "key_concepts", "after_item": 1},
                                  {"marker": "IMG7", "section": "key_concepts"},
                                  {"marker": "IMG1", "section": "examples"}])
    assert sheets.placed_figures(sheet, offered) == [
        {**offered[0], "section": "key_concepts", "after_item": 1}]


def test_sheet_images_skip_figures_the_request_course_cannot_see(monkeypatch):
    from app.api import chat as chat_api
    from app.ingestion import document_images
    seen = []

    def image_path(image_id, course_id, document_id, visible):
        seen.append((image_id, course_id))
        return None

    monkeypatch.setattr(document_images, "image_path", image_path)
    placed = [{"image_id": "i1", "document_id": "d", "section": "key_concepts"}]
    assert chat_api._sheet_images(placed, 7) == [] and seen == [("i1", 7)]


# --------------------------------------------------------------------------- PDF
def png(width=400, height=240) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (width, height), (40, 120, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


SOURCES = [SourceItem(document_id="d1", filename="Course.pdf", page=1, chunk_id="c1",
                      excerpt="", markers=["S1"])]


def test_figure_is_drawn_inside_its_section_with_the_document_caption():
    result = render_study_sheet(sample_sheet(), SOURCES, figures=[
        SheetImage(section="key_concepts", after_item=1, png=png(), caption="Figure 2: The cycle")])
    doc = pymupdf.open(stream=result.pdf, filetype="pdf")
    page = doc[0]
    assert page.get_images() and "Figure 2: The cycle" in page.get_text()
    image_top = page.get_image_rects(page.get_images()[0][0])[0].y0
    first, second = (page.search_for(t)[0].y0 for t in ("Where photosynthesis happens", "Calvin cycle"))
    assert first < image_top < second                            # right after item 1


def test_unreadable_figure_is_skipped_not_fatal():
    result = render_study_sheet(sample_sheet(), SOURCES,
                                figures=[SheetImage(section="key_concepts", png=b"not a png")])
    assert result.pages == 1 and not pymupdf.open(stream=result.pdf, filetype="pdf")[0].get_images()


def test_long_broad_sheet_flows_through_two_readable_columns_over_several_pages():
    long_sheet = sample_sheet(
        key_concepts=[{"name": f"Concept {i}", "explanation": "detail " * 18} for i in range(10)],
        important_details=[f"Point {i}: " + "explanation " * 18 for i in range(16)],
        definitions=[{"term": f"Term {i}", "meaning": "meaning " * 20} for i in range(12)],
        formulas=[{"expression": f"x_{i} = a^2 + b_{i}", "meaning": "what it computes " * 6}
                  for i in range(12)],
    )
    result = render_study_sheet(long_sheet, SOURCES)
    assert result.pages >= 2
    doc = pymupdf.open(stream=result.pdf, filetype="pdf")
    text = "".join(page.get_text() for page in doc)
    for expected in ("Concept 9", "Point 15", "Term 11", "Plants convert light energy"):
        assert expected in text, expected                         # nothing dropped
    sizes = [span["size"] for page in doc for block in page.get_text("dict")["blocks"]
             for line in block.get("lines", []) for span in line["spans"]
             if span["text"].startswith(("Point", "Concept"))]
    assert min(sizes) >= DEFAULT_THEME.min_body_size - 0.01 >= 8.8 - 0.01
    middle = doc[0].rect.width / 2
    lefts = {round(hit.x0 < middle) for page in doc
             for t in ("Point", "Concept", "Term") for hit in page.search_for(t)}
    assert lefts == {0, 1}                                       # both columns are used
