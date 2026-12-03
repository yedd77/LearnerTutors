"""End-to-end visual pipeline scenarios (A-G) plus extraction, topic boundaries and image endpoints.

Offline: the vision model is the ``vision`` fake from test_image_descriptions
(it answers by the picture's colour), relevance judging is ``figure_judge``,
generation is ``stub_generation`` and embeddings are the conftest fakes.
"""
from io import BytesIO
import json
import threading
import time

import fitz
from docx import Document
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from app.services import document_images as images_service
from app.services import image_descriptions, vector_store
from app.services.document_parser import extract_document, extract_sections
from app.services.llm_provider import ProviderError
from test_document_images import ask, flat_png, png, upload
from test_image_descriptions import UNDERSTANDING, VISION_ON, analyses, image_records, vision  # noqa: F401
from test_index_jobs import wait_done

DAISY_RED, DAISY_WHITE = (230, 40, 40), (245, 245, 245)
CROSSOVER_BLUE, CREST_GOLD = (40, 60, 220), (212, 175, 55)


def by_colour(table: dict):
    """A vision reply chosen by the picture's background colour (top-right corner)."""
    def reply(image: bytes, instructions: str):
        with Image.open(BytesIO(image)) as picture:
            colour = picture.convert("RGB").getpixel((picture.width - 5, 5))
        for known, understanding in table.items():
            if all(abs(a - b) <= 12 for a, b in zip(colour, known)):
                return {**UNDERSTANDING, **understanding}
        return {**UNDERSTANDING, "classification": "uncertain"}
    return reply


def heading_page(doc, heading: str, body: str):
    page = doc.new_page(width=960, height=540)                       # slide-shaped page
    page.insert_text((40, 60), heading, fontsize=28)
    y = 110
    for line in body.split("\n"):
        page.insert_text((40, y), line, fontsize=12)
        y += 18
    return page


def draw_flowchart(page, x=100, y=200):
    """A drawn 3x3 flowchart (no picture object): boxes joined by arrows, about 250x160 pt."""
    for row in range(3):
        for col in range(3):
            left, top = x + col * 90, y + row * 60
            page.draw_rect(fitz.Rect(left, top, left + 70, top + 40), color=(0, 0, 0), fill=(0.2, 0.5, 0.9))
            if col < 2:
                page.draw_line(fitz.Point(left + 70, top + 20), fitz.Point(left + 90, top + 20), color=(0, 0, 0))
            if row < 2:
                page.draw_line(fitz.Point(left + 35, top + 40), fitz.Point(left + 35, top + 60), color=(0, 0, 0))


def tobytes(doc) -> bytes:
    data = doc.tobytes()
    doc.close()
    return data


# --------------------------------------------------------------------------- extraction
def test_pdf_soft_masks_are_applied_and_positions_recorded():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A shadowed picture follows.", fontsize=11)
    page.insert_image(fitz.Rect(72, 100, 272, 250), stream=flat_png(alpha=110))     # drop shadow
    page.insert_image(fitz.Rect(76, 104, 268, 246), stream=png())
    sections, skipped = extract_document("a.pdf", tobytes(doc))
    shadow, picture = sections[0]["images"]
    with Image.open(BytesIO(shadow["data"])) as decoded:
        assert decoded.mode == "RGBA"                    # the mask came with it, not a black box
    assert shadow["bbox"] == [72.0, 100.0, 272.0, 250.0] and picture["method"] == "embedded"
    assert 0 < picture["page_share"] < 0.2 and skipped == []
    assert images_service.screen_image(shadow["data"]) == images_service.Skipped(
        "low_information_image", "uniform colour (drop shadow, fill or blank)")


def test_docx_pictures_inside_tables_are_extracted():
    document = Document()
    document.add_paragraph("Results are in the table.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Growth"
    table.cell(0, 1).paragraphs[0].add_run().add_picture(BytesIO(png()))
    buffer = BytesIO()
    document.save(buffer)
    images = [image for section in extract_sections("a.docx", buffer.getvalue())
              for image in section.get("images") or []]
    assert len(images) == 1


def test_pptx_pictures_inside_groups_are_extracted_with_their_position():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "Effects of Mutation"
    group = slide.shapes.add_group_shape()
    group.shapes.add_picture(BytesIO(png()), Inches(1), Inches(2), Inches(2), Inches(1.5))
    buffer = BytesIO()
    presentation.save(buffer)
    [section] = extract_sections("a.pptx", buffer.getvalue())
    [image] = section["images"]
    assert image["caption"] == "Effects of Mutation" and image["page"] == 1
    assert image["bbox"] == [72.0, 144.0, 216.0, 252.0] and 0 < image["page_share"] < 0.1


# --------------------------------------------------------------------------- topic boundaries
def test_neighbour_expansion_never_crosses_a_heading(client, auth, configure):
    configure(CHUNK_SIZE="200", CHUNK_OVERLAP="0", RETRIEVAL_NEIGHBOUR_HITS="1")
    doc = fitz.open()
    heading_page(doc, "Crossover", "Crossover swaps genes between two parent chromosomes.")
    heading_page(doc, "Mutation", "Mutation randomly flips a gene to keep diversity.")
    upload(client, auth, "ga.pdf", tobytes(doc))
    chunks = vector_store._fetch_chunks(1, "lec")
    assert [c["metadata"]["heading"] for c in chunks] == ["Crossover", "Mutation"]
    mutation = [c for c in chunks if c["metadata"]["heading"] == "Mutation"]
    [passage] = vector_store.expand_with_neighbours(mutation, 1, neighbour_hits=1)
    assert passage["chunk_range"] == (1, 1) and "Crossover" not in passage["text"]


# --------------------------------------------------------------------------- Scenario A
def mutation_slide() -> bytes:
    doc = fitz.open()
    heading_page(doc, "Genetic Algorithms", "Genetic algorithms evolve a population of candidate solutions.")
    page = heading_page(doc, "Effects of Mutation",
                        "Mutation changes the colour of daisy petals in the offspring.\n"
                        "A red daisy and a white daisy show the effect of one mutated gene.")
    for x, colour in ((60, DAISY_RED), (520, DAISY_WHITE)):
        page.insert_image(fitz.Rect(x, 200, x + 380, 500), stream=flat_png(alpha=110))   # drop shadow
        page.insert_image(fitz.Rect(x + 5, 205, x + 375, 495), stream=png(colour=colour))
    return tobytes(doc)


def test_scenario_a_both_mutation_images_are_found_on_the_right_slide(
        client, auth, configure, vision, stub_generation, figure_judge):
    configure(**VISION_ON)
    vision.reply = by_colour({
        DAISY_RED: {"description": "A red daisy flower.", "main_subject": "mutated daisy"},
        DAISY_WHITE: {"description": "A white daisy flower.", "main_subject": "original daisy"},
    })
    upload(client, auth, "week9.pdf", mutation_slide())
    report = images_service.diagnostics(1, "lec")
    assert report["stored"] == 2                                   # both daisies, no black shadows
    assert report["skipped_by_reason"] == {"low_information_image": 2}      # both shadows, one row
    assert {image["heading"] for image in report["images"]} == {"Effects of Mutation"}

    stub_generation.answer = "Mutation changes petal colour [S1].\n[IMG1]\n[IMG2]"
    body = ask(client, auth, "What are the effects of mutation?")
    assert len(body["images"]) == 2
    assert {image["page"] for image in body["images"]} == {2}
    assert {image["caption"] for image in body["images"]} == {"A red daisy flower.", "A white daisy flower."}


# --------------------------------------------------------------------------- Scenario B
def test_scenario_b_crossover_diagram_is_rejected_for_a_mutation_question(
        client, auth, configure, vision, stub_generation, figure_judge):
    configure(CHUNK_SIZE="200", CHUNK_OVERLAP="0", RETRIEVAL_NEIGHBOUR_HITS="2", **VISION_ON)
    vision.reply = by_colour({CROSSOVER_BLUE: {
        "description": "Two parent chromosomes exchange segments at a crossover point.",
        "main_subject": "single-point crossover"}})
    doc = fitz.open()
    page = heading_page(doc, "Crossover", "Crossover combines two parents into offspring.")
    page.insert_image(fitz.Rect(60, 200, 460, 500), stream=png(colour=CROSSOVER_BLUE))
    heading_page(doc, "Mutation", "Mutation randomly flips a gene of one offspring.")
    upload(client, auth, "week3.pdf", tobytes(doc))

    figure_judge.rules = [("crossover", {"relevant": False, "relationship": "unrelated",
                                         "reason": "shows crossover", "confidence": 0.95})]
    stub_generation.answer = "Mutation flips a gene [S1].\n[IMG1]"
    body = ask(client, auth, "What is mutation?")
    for context in body["retrieved_contexts"]:
        assert not ("Crossover combines" in context and "Mutation randomly" in context)   # no merge
    # The crossover diagram really reaches the judge (it is a search hit, so Stage 1 keeps it) ...
    assert len(figure_judge.calls) == 1
    assert "crossover point" in figure_judge.calls[0]["figure"]
    # ... and the judge's verdict rejects it: counted as a clear Stage 2 mismatch, no vision call.
    from app.services import figure_relevance
    counts = figure_relevance.metrics_snapshot()
    assert counts["stage2_calls"] == 1 and counts["stage2_rejected"] == 1
    assert counts.get("stage3_calls", 0) == 0 and counts.get("figures_approved", 0) == 0
    assert "images" not in body and "[IMG1]" not in body["answer"]
    assert "Figures" not in stub_generation.calls[0]["context"]


# --------------------------------------------------------------------------- Scenario C
def test_scenario_c_decorative_crest_is_never_a_candidate(
        client, auth, configure, vision, stub_generation, figure_judge):
    configure(**VISION_ON)
    vision.reply = by_colour({CREST_GOLD: {"description": "A national coat of arms.", "image_type": "logo",
                                           "classification": "decorative", "educational_purpose": ""}})
    doc = fitz.open()
    page = heading_page(doc, "Week 9 Lecture", "Faculty of Information Technology, week 9 lecture title page.")
    page.insert_image(fitz.Rect(40, 150, 240, 350), stream=png(colour=CREST_GOLD))
    upload(client, auth, "week9.pdf", tobytes(doc))
    [entry] = images_service.diagnostics(1, "lec")["images"]
    assert entry["classification"] == "decorative" and entry["indexed"] is False

    stub_generation.answer = "It is the week 9 title page [S1].\n[IMG1]"
    body = ask(client, auth, "What is on the week 9 lecture title page?")
    assert figure_judge.calls == [] and "images" not in body


# --------------------------------------------------------------------------- Scenario D
def test_scenario_d_vector_figure_is_recovered_as_a_cropped_region(client, auth, configure, vision):
    configure(**VISION_ON)
    vision.regions = [[100, 300, 500, 900]]                        # 0-1000 of the page
    vision.reply = {**UNDERSTANDING, "description": "A flowchart of roulette wheel selection."}
    doc = fitz.open()
    page = heading_page(doc, "Selection", "Roulette wheel selection picks parents by fitness.")
    draw_flowchart(page)
    upload(client, auth, "selection.pdf", tobytes(doc))

    assert [call["kind"] for call in vision.calls].count("regions") == 1
    [entry] = images_service.diagnostics(1, "lec")["images"]
    assert entry["method"] == "vision_region" and entry["page"] == 1
    assert entry["bbox"] == [96.0, 162.0, 480.0, 486.0]
    assert 0.2 < entry["page_share"] < 0.3                        # a crop, never the whole page
    assert entry["description"] == "A flowchart of roulette wheel selection."
    with Image.open(BytesIO(images_service.stored_png(1, "lec", entry["image_id"]))) as crop:
        assert crop.size == (768, 648)                             # 2x render of the region


def test_scenario_d_recovery_is_off_without_vision(client, auth, vision):
    doc = fitz.open()
    page = heading_page(doc, "Selection", "Roulette wheel selection picks parents by fitness.")
    for i in range(10):
        page.draw_rect(fitz.Rect(100 + 40 * i, 200, 130 + 40 * i, 240), color=(0, 0, 0))
    upload(client, auth, "selection.pdf", tobytes(doc))
    assert vision.calls == [] and images_service.read_manifest(1, "lec") is None


# --------------------------------------------------------------------------- Scenario E
def test_scenario_e_no_relevant_image_means_no_images(client, auth, configure, vision, stub_generation,
                                                     figure_judge):
    configure(**VISION_ON)
    upload(client, auth, "week9.pdf", mutation_slide())
    figure_judge.default = {"relevant": False, "relationship": "contextual", "reason": "same slide only",
                            "confidence": 0.9}
    stub_generation.answer = "Mutation keeps diversity [S1].\n[IMG1]\nMore text."
    body = ask(client, auth, "Why is mutation used?")
    assert figure_judge.calls                                       # candidates were judged ...
    assert "Figures" not in stub_generation.calls[0]["context"]     # ... none offered
    assert "images" not in body and body["answer"] == "Mutation keeps diversity [S1].\nMore text."


# --------------------------------------------------------------------------- Scenario F
def refresh(client, auth, course_id=1, document_id="lec"):
    return client.post("/api/v1/document-images/refresh", headers=auth,
                       params={"course_id": course_id, "document_id": document_id})


def test_scenario_f_legacy_document_is_refreshed_without_reupload(client, auth, configure, vision):
    doc = fitz.open()
    page = heading_page(doc, "Effects of Mutation", "Mutation changes the colour of daisy petals.")
    page.insert_image(fitz.Rect(60, 200, 440, 500), stream=png(colour=DAISY_RED))
    page.insert_image(fitz.Rect(520, 200, 900, 500), stream=png(colour=DAISY_WHITE))
    upload(client, auth, "week9.pdf", tobytes(doc))                 # indexed without vision
    configure(**VISION_ON)
    key = image_descriptions.vision_id(image_descriptions.vision_selection())
    first, second = images_service._manifest(1, "lec")
    # Simulate an older backend: a version-1 manifest, one image analysed, no image records.
    valid = {**{k: first[k] for k in ("image_id", "anchor", "caption", "page", "width", "height")},
             **UNDERSTANDING, "description": "Kept analysis.", "vision": key, "vision_status": "ok"}
    legacy = {k: second[k] for k in ("image_id", "anchor", "caption", "page", "width", "height")}
    manifest = images_service._folder(1, "lec") / "manifest.json"
    manifest.write_text(json.dumps({"course_id": 1, "document_id": "lec", "images": [valid, legacy]}),
                        encoding="utf-8")
    vector_store.delete_image_records("lec", 1)

    assert refresh(client, auth, course_id=2).status_code == 404    # another course: nothing to see
    job = refresh(client, auth).json()
    done = wait_done(client, auth, job["job_id"])
    assert done["status"] == "ready", done
    assert done["result"]["reused"] == 1 and done["result"]["analysed"] == 1
    assert done["result"]["context_filled"] == 2
    assert len(analyses(vision)) == 1                               # only the legacy image
    kept, analysed = images_service._manifest(1, "lec")
    assert kept["description"] == "Kept analysis."
    assert analysed["vision_status"] == "ok" and analysed["heading"] == "Effects of Mutation"
    assert "daisy petals" in analysed["text_before"] + analysed["text_after"]
    assert len(image_records()) == 2

    done = wait_done(client, auth, refresh(client, auth).json()["job_id"])
    assert done["result"]["reused"] == 2 and len(analyses(vision)) == 1    # idempotent
    assert len(image_records()) == 2                                       # no duplicates


def test_diagnostics_report_without_storage_paths(client, auth, configure, vision):
    configure(**VISION_ON)
    upload(client, auth, "week9.pdf", mutation_slide())
    url = "/api/v1/document-images/diagnostics"
    assert client.get(url, params={"course_id": 1, "document_id": "lec"}).status_code == 401
    assert client.get(url, headers=auth, params={"course_id": 2, "document_id": "lec"}).status_code == 404
    report = client.get(url, headers=auth, params={"course_id": 1, "document_id": "lec"}).json()
    assert report["stored"] == 2 and report["vision_status"] == {"ok": 2}
    assert report["skipped_count"] == 2
    image = report["images"][0]
    assert {"method", "width", "height", "original_width", "vision_status", "classification",
            "heading", "text_before", "indexed"} <= set(image)
    text = json.dumps(report)
    assert "document_images" not in text and ".png" not in text and "storage" not in text


# --------------------------------------------------------------------------- Scenario G
def test_scenario_g_text_is_searchable_while_images_are_analysed(client, auth, configure, vision,
                                                                 stub_generation):
    """Text-first indexing: the job is ready (text searchable, questions answered) while the
    vision requests are still running in the follow-up image job; the figures arrive later."""
    configure(**VISION_ON)
    upload(client, auth, "notes.txt", b"Mitochondria produce ATP.", document_id="ready-doc")
    entered, release = threading.Event(), threading.Event()

    def slow_reply(image, instructions):
        entered.set()
        assert release.wait(10), "vision was never released"
        return UNDERSTANDING

    vision.reply = slow_reply
    response = client.post("/api/v1/documents/index-jobs", headers=auth,
                           files={"file": ("week9.pdf", mutation_slide(), "application/pdf")},
                           data={"document_id": "lec", "course_id": "1", "owner_id": "10",
                                 "visibility": "course"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    try:
        done = wait_done(client, auth, job_id)                          # ready before any vision answer
        assert done["status"] == "ready" and done["stage"] == "done"
        assert entered.wait(10)                                         # the image job is running now
        assert not release.is_set()
        started = time.perf_counter()
        body = ask(client, auth, "What do the effects of mutation do to a flower?")
        assert body["answer"] and time.perf_counter() - started < 5      # the text answers meanwhile
        assert "images" not in body                                      # pending figures never shown
        assert vector_store.search_images(["mutation daisy"], 1, True, 5) == []
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        retained = images_service.diagnostics(1, "lec")["retention"].get("retained", 0)
        if retained:
            break
        time.sleep(0.05)
    assert retained == 2                                                 # both daisies, once analysed
    assert len(image_records()) == 2


def test_scenario_g_failed_analyses_are_retried_by_a_refresh(client, auth, configure, vision):
    configure(**VISION_ON)
    vision.error = ProviderError("openai returned HTTP 500", retryable=False)
    upload(client, auth, "week9.pdf", mutation_slide())
    assert {e["vision_status"] for e in images_service._manifest(1, "lec")} == {"failed"}

    vision.error = None
    done = wait_done(client, auth, refresh(client, auth).json()["job_id"])
    assert done["status"] == "ready" and done["result"]["analysed"] == 2
    assert {e["vision_status"] for e in images_service._manifest(1, "lec")} == {"ok"}
    assert len(image_records()) == 2


def test_refresh_is_refused_while_the_document_is_indexing(client, auth, configure, monkeypatch):
    import app.services.index_jobs as index_jobs

    upload(client, auth, "week9.pdf", mutation_slide())
    run, _ = index_jobs.create("lec", 1, "week9.pdf", "other-content", background=False)
    try:
        assert refresh(client, auth).status_code == 409
    finally:
        index_jobs.finish(run["job_id"])
