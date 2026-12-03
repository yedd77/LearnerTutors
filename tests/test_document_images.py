"""Images in course documents: extraction, anchoring, storage, [IMGn] markers and serving.

All offline: embeddings are the conftest fakes and generation is stubbed.
"""
from io import BytesIO

import fitz
import pytest
from docx import Document
from docx.shared import Inches as DocxInches
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from app.prompt_builder import _core_prompt
from app.services import document_images as images_service
from app.services import retrieval
from app.services.chunker import chunk_sections
from app.services.document_parser import extract_sections
from helpers import chat_body

CHAT = "/api/v1/chat"


def png(width=200, height=150, colour=(200, 30, 30)) -> bytes:
    """A picture with some content (a flat colour block would be filtered as a fill/shadow)."""
    from PIL import ImageDraw

    image = Image.new("RGB", (width, height), colour)
    draw = ImageDraw.Draw(image)
    draw.rectangle((width // 4, height // 4, width * 3 // 4, height * 3 // 4), fill=(20, 20, 20))
    draw.line((0, 0, width, height), fill=(250, 250, 250), width=3)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def flat_png(width=200, height=150, colour=(0, 0, 0), alpha=None) -> bytes:
    """A uniform image, e.g. a drop shadow (black, shape only in the alpha channel)."""
    if alpha is None:
        image = Image.new("RGB", (width, height), colour)
    else:
        image = Image.new("RGBA", (width, height), (*colour, 0))
        mask = Image.linear_gradient("L").resize((width, height)).point(lambda v: v * alpha // 255)
        image.putalpha(mask)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def pdf_with_figure(caption="Figure 1: The Krebs cycle") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "The Krebs cycle releases energy from acetyl-CoA.", fontsize=11)
    page.insert_image(fitz.Rect(72, 100, 272, 250), stream=png())
    page.insert_text((72, 280), caption, fontsize=11)
    page.insert_text((72, 320), "Oxaloacetate is regenerated at the end.", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def upload(client, auth, filename, content, document_id="lec", course_id=1):
    response = client.post(
        "/api/v1/documents/index", headers=auth,
        files={"file": (filename, content, "application/octet-stream")},
        data={"document_id": document_id, "course_id": str(course_id), "owner_id": "10",
              "visibility": "course"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def ask(client, auth, question, **extra):
    response = client.post(CHAT, headers=auth, json=chat_body(question, **extra))
    assert response.status_code == 200, response.text
    return response.json()


def occurrence(ref, offset, data=None, digest=None, caption=None, page=1, page_share=None):
    image = {"ref": ref, "hash": digest or f"h{ref}", "data": data or png(), "offset": offset,
             "caption": caption, "page": page, "method": "embedded"}
    if page_share is not None:
        image["page_share"] = page_share
    return image


# --------------------------------------------------------------------------- extraction
def test_pdf_image_position_and_caption():
    [section] = extract_sections("a.pdf", pdf_with_figure())
    [image] = section["images"]
    before = section["text"][:image["offset"]]
    assert before.rstrip().endswith("acetyl-CoA.") and "Oxaloacetate" not in before
    assert image["caption"] == "Figure 1: The Krebs cycle" and image["page"] == 1


def test_pdf_without_caption_line_has_no_caption():
    [section] = extract_sections("a.pdf", pdf_with_figure(caption="Plain text after the image."))
    assert section["images"][0]["caption"] is None


def test_docx_inline_picture_with_alt_text():
    doc = Document()
    doc.add_paragraph("Insulin lowers blood glucose.")
    doc.add_picture(BytesIO(png()), width=DocxInches(2))
    doc.inline_shapes[0]._inline.docPr.set("descr", "Insulin signalling pathway")
    doc.add_paragraph("Glucagon raises it.")
    buffer = BytesIO()
    doc.save(buffer)
    [section] = extract_sections("a.docx", buffer.getvalue())
    [image] = section["images"]
    assert section["text"][:image["offset"]].endswith("Insulin lowers blood glucose.")
    assert image["caption"] == "Insulin signalling pathway"


def test_pptx_picture_uses_slide_title_as_caption():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])     # title only
    slide.shapes.title.text = "Drug absorption"
    slide.shapes.add_picture(BytesIO(png()), Inches(1), Inches(2))
    buffer = BytesIO()
    presentation.save(buffer)
    [section] = extract_sections("a.pptx", buffer.getvalue())
    assert section["images"][0]["caption"] == "Drug absorption"


# --------------------------------------------------------------------------- anchoring
def test_images_anchor_between_chunks(configure):
    configure(CHUNK_SIZE="200", CHUNK_OVERLAP="0")
    x = "Chunk X sentence about enzymes. " * 6          # ~200 chars: fills one chunk
    y = "Chunk Y sentence about substrates. " * 2
    z = "Chunk Z closing sentence."
    text = x + y + z
    section = {"page": 1, "text": text, "images": [
        occurrence(1, len(x)),                          # after X, before Y
        occurrence(2, len(text)),                       # after Z
    ]}
    chunks = chunk_sections([section])
    owner = {ref: c["chunk_index"] for c in chunks for ref in c.get("image_refs", [])}
    assert "Chunk X" in chunks[owner[1]]["text"] and "Chunk Y" not in chunks[owner[1]]["text"]
    assert chunks[owner[2]]["text"].endswith("Chunk Z closing sentence.")
    assert all("image" not in c["text"].lower() for c in chunks)       # images never enter the text


def test_image_before_any_text_and_image_only_sections():
    chunks = chunk_sections([
        {"page": 1, "text": "First slide text.", "images": [occurrence(1, 0)]},
        {"page": 2, "text": "", "images": [occurrence(2, 0)]},           # picture-only slide
    ])
    assert chunks[0]["image_refs_before"] == [1]
    assert chunks[0]["image_refs"] == [2]


def test_sections_without_images_are_unchanged():
    assert chunk_sections([{"page": 1, "text": "Plain."}]) == [
        {"page": 1, "heading": None, "text": "Plain.", "chunk_index": 0}]


# --------------------------------------------------------------------------- storage
def stored(course_id, document_id):
    return images_service._manifest(course_id, document_id)


def test_store_filters_icons_backgrounds_shadows_and_unreadable_files():
    sections = [{"page": 1, "text": "t", "images": [
        occurrence(1, 0, data=png(50, 50)),                                  # icon
        occurrence(2, 0, digest="logo"), occurrence(3, 0, digest="logo"),
        occurrence(4, 0, digest="logo"),                                     # repeated small logo: kept once
        occurrence(5, 0, data=b"not an image"),                              # e.g. EMF
        occurrence(6, 0, data=png(3200, 800)),                               # kept, scaled down
        *[occurrence(7 + i, 0, digest="bg", page_share=1.0, data=png(colour=(0, 90, 0)))
          for i in range(3)],                                                # slide background
        occurrence(10, 0, data=flat_png(alpha=110)),                         # drop shadow
        occurrence(11, 0, data=flat_png(colour=(255, 255, 255))),            # blank box
    ]}]
    chunks = [{"chunk_index": 0, "image_refs": list(range(1, 12))}]
    assert images_service.store_document_images(1, "doc", sections, chunks) == 1
    [wide] = stored(1, "doc")
    assert (wide["width"], wide["height"]) == (1600, 400) and wide["anchor"] == 0
    assert (wide["original_width"], wide["original_height"]) == (3200, 800)
    assert wide["method"] == "embedded" and wide["content_hash"] == "h6"
    skipped = images_service.read_manifest(1, "doc")["skipped"]
    reasons = {}
    for row in skipped:                                  # one row per distinct picture; sum the counts
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + row["count"]
    assert reasons == {"below_minimum_dimensions": 1, "likely_decorative_icon": 3,
                       "unreadable_image": 1, "repeated_background": 3, "low_information_image": 2}


def test_reindex_replaces_and_delete_removes_images():
    sections = [{"page": 1, "text": "t", "images": [occurrence(1, 0, digest="a")]}]
    images_service.store_document_images(1, "doc", sections, [{"chunk_index": 0, "image_refs": [1]}])
    first = stored(1, "doc")[0]["image_id"]
    sections = [{"page": 1, "text": "t", "images": [occurrence(1, 0, digest="b", data=png(colour=(0, 0, 255)))]}]
    images_service.store_document_images(1, "doc", sections, [{"chunk_index": 0, "image_refs": [1]}])
    [entry] = stored(1, "doc")
    assert entry["image_id"] != first
    assert not (images_service._folder(1, "doc") / f"{first}.png").exists()
    images_service.delete_document_images(1, "doc")
    assert stored(1, "doc") == []


def test_manifest_of_another_course_is_never_read():
    sections = [{"page": 1, "text": "t", "images": [occurrence(1, 0)]}]
    images_service.store_document_images(1, "doc", sections, [{"chunk_index": 0, "image_refs": [1]}])
    assert stored(2, "doc") == []


# --------------------------------------------------------------------------- page candidates / context
def test_page_candidates_stay_inside_the_passage_and_its_heading(monkeypatch):
    manifest = [{"image_id": "a" * 32, "anchor": 3, "caption": "previous slide", "page": 1},
                {"image_id": "b" * 32, "anchor": 5, "caption": "inside", "page": 2, "heading": "Mutation"},
                {"image_id": "c" * 32, "anchor": 6, "caption": "other topic", "page": 2,
                 "heading": "Crossover"},
                {"image_id": "d" * 32, "anchor": 9, "caption": None, "page": 4}]
    monkeypatch.setattr(images_service, "_manifest", lambda course, doc: manifest)
    passage = {"text": "0123456789ABCDEF",
               "metadata": {"document_id": "d", "filename": "d.pdf", "heading": "Mutation"},
               "chunk_range": (4, 6), "chunk_ends": {4: 5, 5: 10, 6: 16}}
    found = images_service.page_candidates([passage], 1)
    assert [c["entry"]["caption"] for c in found] == ["inside"]
    assert found[0]["document_id"] == "d" and found[0]["filename"] == "d.pdf"


def test_figures_are_listed_after_the_passages_not_inside_them():
    from app.services.retrieval import build_context_and_sources

    passage = {"chunk_id": "c", "text": "Before. After.", "metadata": {"document_id": "d", "page": 1}}
    context, _ = build_context_and_sources(
        [passage], [{"marker": "IMG1", "caption": "Krebs [cycle]", "filename": "d.pdf", "page": 3,
                     "heading": "Energy", "description": "A circular diagram with eight steps."}])
    assert "[S1] File: Unknown; page/slide: 1\nBefore. After." in context
    assert "[IMG1] File: d.pdf; page/slide: 3; section: Energy" in context
    assert "Caption: Krebs cycle" in context and "Shows: A circular diagram with eight steps." in context
    assert context.index("[S1]") < context.index("[IMG1]")
    assert passage["text"] == "Before. After."


def test_figure_gets_its_passage_and_why_it_helps_but_no_surrounding_text():
    # Surrounding document text goes to the relevance judge only; an approved
    # figure is described to the answer model by its caption/analysis.
    context, _ = retrieval.build_context_and_sources(
        [{"chunk_id": "c1", "text": "Crossover swaps genes.", "metadata": {"filename": "w9.pdf", "page": 4}}],
        [{"marker": "IMG1", "filename": "w9.pdf", "page": 4, "caption": "image on page 4",
          "description": "", "passage": 1, "reason": "Shows the swap the answer explains.",
          "text_before": "Single-point crossover:", "text_after": "Children keep both parents' genes."}])
    figures = context.split("[IMG1]", 1)[1]
    assert "Belongs with: [S1]" in figures
    assert "Why it helps: Shows the swap the answer explains." in figures
    assert "Single-point crossover:" not in figures and "Children keep" not in figures
    assert "Caption:" not in figures                      # the generic label is not a caption


def test_described_figure_does_not_repeat_surrounding_text():
    context, _ = retrieval.build_context_and_sources(
        [{"chunk_id": "c1", "text": "x", "metadata": {"page": 1}}],
        [{"marker": "IMG1", "page": 1, "caption": "Fig 1", "description": "A flowchart.",
          "text_before": "before", "text_after": "after"}])
    assert "Shows: A flowchart." in context and "Text before it" not in context


def test_resolve_markers_keeps_only_supplied_markers_once():
    images = [{"marker": "IMG1"}, {"marker": "IMG2"}]
    answer, resolved = images_service.resolve_markers(
        "Intro.\n[IMG1: Krebs]\nMore.\n[IMG7]\n[IMG1]\nEnd.", images)
    # Dropped markers alone on their line take the line with them: no blank gap.
    assert answer == "Intro.\n[IMG1]\nMore.\nEnd."
    assert [(i["marker"], i["placed"]) for i in resolved] == [("IMG1", True), ("IMG2", False)]


def _three_images():
    return [{"marker": "IMG1"}, {"marker": "IMG2"}, {"marker": "IMG3"}]


def test_resolve_markers_keeps_only_the_first_two_in_answer_order():
    stats: dict = {}
    answer, resolved = images_service.resolve_markers(
        "Intro.\n\n[IMG1]\n\nLoading dose.\n\n[IMG3]\n\nMaintenance.\n\n[IMG2]\n\nEnd.",
        _three_images(), stats=stats)
    assert answer == "Intro.\n\n[IMG1]\n\nLoading dose.\n\n[IMG3]\n\nMaintenance.\n\nEnd."
    assert "[IMG2]" not in answer and "\n\n\n" not in answer
    assert {i["marker"]: i["placed"] for i in resolved} == {"IMG1": True, "IMG2": False, "IMG3": True}
    assert stats == {"over_limit": 1}


def test_repeated_marker_counts_once_toward_the_limit():
    stats: dict = {}
    answer, resolved = images_service.resolve_markers(
        "A.\n[IMG1]\nB.\n[IMG1]\nC.\n[IMG2]\nD.", _three_images(), stats=stats)
    assert answer == "A.\n[IMG1]\nB.\nC.\n[IMG2]\nD."
    assert [i["placed"] for i in resolved] == [True, True, False]
    assert stats == {"over_limit": 0}


def test_unknown_markers_do_not_use_a_slot():
    answer, resolved = images_service.resolve_markers(
        "A.\n[IMG9]\nB.\n[IMG2]\nC.\n[IMG3]\nD.", _three_images())
    assert answer == "A.\nB.\n[IMG2]\nC.\n[IMG3]\nD."
    assert [i["placed"] for i in resolved] == [False, True, True]


@pytest.mark.parametrize("text", [
    "No figures here.\n\nJust text.",
    "One.\n\n[IMG2]\n\nDone.",
    "One.\n\n[IMG1]\n\nTwo.\n\n[IMG3]\n\nDone.",
])
def test_answers_within_the_limit_are_unchanged(text):
    stats: dict = {}
    answer, _ = images_service.resolve_markers(text, _three_images(), stats=stats)
    assert answer == text
    assert stats == {"over_limit": 0}


def test_inline_markers_move_after_their_sentence():
    # The frontend only renders a figure for a line holding just [IMGn].
    answer, _ = images_service.resolve_markers(
        "See [IMG1] and [IMG2] and [IMG3] here.", _three_images())
    assert answer == "See and and here.\n\n[IMG1]\n\n[IMG2]"


@pytest.mark.parametrize("line", [
    "[IMG1]: This figure illustrates the effect of mutation.",
    "[IMG1] - This figure illustrates the effect of mutation.",
    "[IMG1: Mutation] This figure illustrates the effect of mutation.",
])
def test_marker_with_a_caption_on_its_line_gets_its_own_line(line):
    answer, resolved = images_service.resolve_markers(
        f"Mutation flips a gene.\n\n{line}\n\nDone.", _three_images())
    assert answer == ("Mutation flips a gene.\n\n[IMG1]\n\n"
                      "This figure illustrates the effect of mutation.\n\nDone.")
    assert resolved[0]["placed"] is True


def test_figure_cited_by_caption_number_becomes_its_marker():
    images = [{"marker": "IMG1", "caption": "Fig. 29.1 represents a typical plasma concentration profile"},
              {"marker": "IMG2", "caption": "FIGURE 29.2 Loading and maintenance dose."}]
    answer, resolved = images_service.resolve_markers(
        "C0 is the peak.\n\n### Figures\n\n- [Fig. 29.1B]: This figure shows C0 and Cmin.\n\nEnd.", images)
    assert "\n\n[IMG1]\n\n" in answer and "Fig. 29.1B" not in answer
    assert [i["placed"] for i in resolved] == [True, False]


@pytest.mark.parametrize("section", [
    "**Figure:**\nThis figure illustrates the process of crossing-over during meiosis.",
    "Figure:\n\nThis figure illustrates the process of crossing-over during meiosis.",
    "### Figures\n\n- [Fig. 29.1B]: This figure illustrates the plasma concentration profile.",
    "This diagram shows the chiasmata linking the chromosomes.",
    # Label and description on one line (seen from qwen2.5:7b-instruct).
    "Figure : This diagram illustrates the effect of mutation in a simple genetic algorithm.",
    "**Figure**: This diagram illustrates the effect of mutation.",
    "**Figure 2:** A single bit flip produces a new solution.",
    "*Figure*: Mutation flips one bit.",
    "- Fig. 3 – The mutated offspring differs in one gene.",
    "Diagram: Each bit has a 1% chance of flipping.",
])
def test_description_of_an_unshown_figure_is_removed(section):
    answer, resolved = images_service.resolve_markers(
        f"Crossing-over swaps segments.\n\n{section}\n\nThis keeps diversity.", [])
    assert answer == "Crossing-over swaps segments.\n\nThis keeps diversity."
    assert resolved == []


def test_figure_text_stays_when_a_figure_is_shown_or_is_part_of_the_explanation():
    shown = "Mutation.\n\n[IMG1]\n\nThis figure illustrates the effect of mutation."
    assert images_service.resolve_markers(shown, _three_images())[0] == shown
    prose = "Figure skating is unrelated.\n\nThe figures show a 20% rise in the data."
    assert images_service.resolve_markers(prose, [])[0] == prose
    # A shown figure keeps its one-line label text.
    labelled = "Mutation.\n\n[IMG1]\n\nFigure: one bit flips."
    assert images_service.resolve_markers(labelled, _three_images())[0] == labelled
    # Only the label line goes; the rest of its paragraph stays.
    mixed = "Mutation rate is 1%.\nFigure: A bit flip.\nLow rates keep good solutions."
    assert (images_service.resolve_markers(mixed, [])[0]
            == "Mutation rate is 1%.\nLow rates keep good solutions.")


def test_figure_number_not_supplied_or_ambiguous_is_left_alone():
    images = [{"marker": "IMG1", "caption": "Figure 3 A"}, {"marker": "IMG2", "caption": "Figure 3 B"}]
    answer, resolved = images_service.resolve_markers("See [Fig. 3] and [Figure 9].", images)
    assert answer == "See [Fig. 3] and [Figure 9]."
    assert not any(i["placed"] for i in resolved)


def test_answer_that_is_only_a_captioned_marker_still_renders_the_figure():
    answer, _ = images_service.resolve_markers(
        "[IMG1]: This figure illustrates the effect of mutation.", _three_images())
    assert answer.split("\n\n") == ["[IMG1]", "This figure illustrates the effect of mutation."]


def test_answer_format_prompt_explains_figure_markers():
    core = _core_prompt()
    assert "[IMG1]" in core
    assert "at most 2 figures" in core


# --------------------------------------------------------------------------- end to end
def test_answer_places_the_figure_and_moodle_can_fetch_it(client, auth, stub_generation, figure_judge):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    stub_generation.answer = "The cycle regenerates oxaloacetate [S1].\n[IMG1]\n[IMG5]"
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    context = stub_generation.calls[0]["context"]
    assert "[IMG1] File: krebs.pdf; page/slide: 1" in context
    assert "Caption: Figure 1: The Krebs cycle" in context
    [check] = figure_judge.calls                                # one candidate, judged once
    assert "Original caption: Figure 1: The Krebs cycle" in check["figure"]
    assert "acetyl-CoA" in check["figure"]                      # nearby text helps the judge
    assert body["answer"] == "The cycle regenerates oxaloacetate [S1].\n[IMG1]"
    [image] = body["images"]
    assert image["placed"] is True and image["page"] == 1 and image["filename"] == "krebs.pdf"
    assert image["path"] == f"/api/v1/document-images/{image['image_id']}?course_id=1&document_id=lec"
    assert all("[IMG" not in context for context in body["retrieved_contexts"])

    served = client.get(image["path"], headers=auth)
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    assert served.headers["cache-control"] == "private, no-store"
    assert Image.open(BytesIO(served.content)).size == (200, 150)


def test_image_endpoint_enforces_api_key_course_and_visibility(client, auth, stub_generation):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    image_id = stored(1, "lec")[0]["image_id"]
    url = f"/api/v1/document-images/{image_id}"
    assert client.get(url, params={"course_id": 1, "document_id": "lec"}).status_code == 401
    assert client.get(url, headers=auth, params={"course_id": 2, "document_id": "lec"}).status_code == 404
    assert client.get(f"/api/v1/document-images/{'0' * 32}", headers=auth,
                      params={"course_id": 1, "document_id": "lec"}).status_code == 404
    assert client.get("/api/v1/document-images/..%2Fmanifest", headers=auth,
                      params={"course_id": 1, "document_id": "lec"}).status_code == 404

    client.patch("/api/v1/documents/lec/retrieval", headers=auth,
                 params={"course_id": 1}, json={"enabled": False})
    assert client.get(url, headers=auth, params={"course_id": 1, "document_id": "lec"}).status_code == 404
    client.patch("/api/v1/documents/lec/retrieval", headers=auth,
                 params={"course_id": 1}, json={"enabled": True})
    assert client.get(url, headers=auth, params={"course_id": 1, "document_id": "lec"}).status_code == 200

    assert client.delete("/api/v1/documents/lec", headers=auth, params={"course_id": 1}).status_code == 200
    assert client.get(url, headers=auth, params={"course_id": 1, "document_id": "lec"}).status_code == 404
    assert stored(1, "lec") == []


def test_other_course_never_sees_the_figure(client, auth, stub_generation):
    upload(client, auth, "krebs.pdf", pdf_with_figure(), course_id=1)
    body = ask(client, auth, "How does the Krebs cycle release energy?", course_id=2)
    assert "images" not in body


def test_answers_without_figures_keep_the_old_response_shape(client, auth, stub_generation):
    upload(client, auth, "notes.txt", b"Mitochondria produce ATP.")
    body = ask(client, auth, "Where is ATP produced?")
    assert "images" not in body


def test_unplaced_figures_are_not_returned(client, auth, stub_generation, figure_judge):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    assert "[IMG1" in stub_generation.calls[0]["context"]       # offered, but the answer did not place it
    assert "images" not in body


def test_figures_judged_irrelevant_are_never_offered(client, auth, stub_generation, figure_judge):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    figure_judge.default = {"relevant": False, "relationship": "unrelated", "reason": "x",
                            "confidence": 0.9}
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    assert "[IMG" not in stub_generation.calls[0]["context"]
    assert "images" not in body and "[IMG1]" not in body["answer"]


def test_a_failed_figure_check_shows_no_figures(client, auth, stub_generation, figure_judge):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    figure_judge.error = TimeoutError()
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    assert body["answer"] == "Answer [S1]."                    # the answer itself still works
    assert "images" not in body


def test_uncaptioned_figures_without_a_vision_model_are_never_offered(client, auth, stub_generation,
                                                                     figure_judge):
    # Without an analysis or a genuine caption a figure stays pending
    # (image_descriptions.decide_retention): never judged, never shown.
    upload(client, auth, "krebs.pdf", pdf_with_figure(caption="Plain text after the image."))
    figure_judge.default = {"relevant": True, "relationship": "direct_illustration", "reason": "x",
                            "confidence": 0.9}
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    assert figure_judge.calls == []
    assert "[IMG" not in stub_generation.calls[0]["context"] and "images" not in body


def test_captioned_figures_with_an_uncertain_verdict_are_rejected(client, auth, stub_generation,
                                                                  figure_judge):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    figure_judge.default = {"relevant": True, "relationship": "uncertain", "reason": "x",
                            "confidence": 0.9}
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    [check] = figure_judge.calls                    # judged from its caption and page text
    assert "acetyl-CoA" in check["figure"]
    assert "[IMG" not in stub_generation.calls[0]["context"] and "images" not in body


@pytest.mark.parametrize("verdict, approved", [
    ({"relevant": True, "relationship": "direct_illustration", "confidence": 0.9}, True),
    ({"relevant": True, "relationship": "supporting_evidence", "confidence": 0.75}, True),
    ({"relevant": True, "relationship": "supporting_evidence", "confidence": 0.5}, False),
    ({"relevant": True, "relationship": "contextual", "confidence": 1.0}, False),
    ({"relevant": False, "relationship": "direct_illustration", "confidence": 1.0}, False),
    ({"relevant": True, "relationship": "uncertain", "confidence": 1.0}, False),
])
def test_only_confident_illustrations_or_evidence_are_approved(verdict, approved):
    from app.services.figure_relevance import FigureJudgement, approved as is_approved

    assert is_approved(FigureJudgement(**verdict), 0.7) is approved


def test_figure_check_off_shows_no_figures(client, auth, configure, stub_generation, figure_judge):
    configure(RAG_FIGURE_CHECK="false")
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "How does the Krebs cycle release energy?")
    assert figure_judge.calls == [] and "images" not in body


def test_approved_figures_are_capped_direct_first(monkeypatch):
    import asyncio

    from app.services import figure_relevance

    candidates = [{"image_id": f"{i}" * 32, "document_id": "d", "filename": "d.pdf",
                   "entry": {"image_id": f"{i}" * 32, "page": i, "caption": f"c{i}"},
                   "sources": ["page"], "score": None, "distance": None} for i in range(1, 5)]
    verdicts = {"1" * 32: ("supporting_evidence", 0.95), "2" * 32: ("contextual", 0.99),
                "3" * 32: ("direct_illustration", 0.8), "4" * 32: ("supporting_evidence", 0.9)}
    monkeypatch.setattr(figure_relevance, "gather_candidates", lambda *args: candidates)

    async def fake_judge(question, candidate, *args):
        relationship, confidence = verdicts[candidate["image_id"]]
        return figure_relevance.FigureJudgement(relevant=relationship != "contextual",
                                                relationship=relationship, confidence=confidence), "text", 1
    monkeypatch.setattr(figure_relevance, "judge", fake_judge)
    images, calls = asyncio.run(figure_relevance.select_figures("q", ["q"], [], 1, True, "openai", "m", None))
    assert calls == 4
    assert [(i["marker"], i["caption"], i["relationship"]) for i in images] == [
        ("IMG1", "c3", "direct_illustration"), ("IMG2", "c1", "supporting_evidence")]


# --------------------------------------------------------------------------- caption text, reminder, selection
def test_caption_includes_the_description_lines_after_the_label():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Rivets join panels that cannot be reached from behind.", fontsize=11)
    page.insert_image(fitz.Rect(72, 100, 272, 250), stream=png())
    page.insert_text((72, 275), "Figure 7.5\nPOP blind rivet: standard open type\n(Tucker Fasteners Ltd)",
                     fontsize=9)
    page.insert_text((72, 340), "Next paragraph of body text.", fontsize=11)
    [section] = extract_sections("a.pdf", doc.tobytes())
    assert section["images"][0]["caption"] == (
        "Figure 7.5 POP blind rivet: standard open type (Tucker Fasteners Ltd)")


def test_caption_stops_at_the_next_caption():
    items = [("image", {}), ("text", "Figure 1", 9, None), ("text", "First figure", 9, None),
             ("text", "Figure 2", 9, None), ("text", "Second figure", 9, None)]
    from app.services.document_parser import _caption_near

    assert _caption_near(items, 0) == "Figure 1 First figure"


def test_figure_reminder_is_added_only_when_the_context_has_figures():
    from app.prompt_builder import build_prompt_bundle
    from app.prompt_router import route_message

    route = route_message("explain rivets")
    with_figures = build_prompt_bundle(route, context="[S1] text\n\nFigures:\n[IMG1] File: a.pdf")
    plain = build_prompt_bundle(route, context="[S1] text only")
    user = with_figures["messages"][1]["content"]
    assert "## Figures" in user and "## Figures" not in plain["messages"][1]["content"]
    assert "at most 2 figures" in user
    assert user.rstrip().endswith("## Explanation")        # the closing cue stays last
