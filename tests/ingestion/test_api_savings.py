"""API-usage optimisations of the visual pipeline: small-image screening, description reuse,
the relevance cascade (local pre-filter, text judge, vision judge), the session-scoped verdict
cache, evidence-based PDF page recovery, and the metrics that show the savings.

Offline: vision calls are the ``vision`` fake of test_image_descriptions, the text judge is the
``figure_judge`` fixture, generation is ``stub_generation``.
"""
from io import BytesIO
import json

import fitz
from PIL import Image, ImageDraw
import pytest

from app.ingestion import document_images as images_service
from app.ingestion import figure_recovery
from app.retrieval import figure_relevance
from app.ingestion.document_parser import extract_sections
from support.documents import ask, png, upload
from support.vision import UNDERSTANDING, VISION_ON, analyses, vision  # noqa: F401
from support.figures import draw_flowchart, heading_page, tobytes

QUESTION = "What does the zymogenase pathway diagram show?"


# --------------------------------------------------------------------------- fixtures
def chart(size=90) -> bytes:
    """A small labelled bar chart: few colours, but many edges."""
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    draw.line((8, 6, 8, size - 8), fill="black")
    draw.line((8, size - 8, size - 6, size - 8), fill="black")
    for i, height in enumerate((20, 35, 28, 50, 42)):
        x = 14 + i * (size - 24) // 5
        draw.rectangle((x, size - 9 - height * size // 100, x + 8, size - 9), outline="black", fill=(60, 90, 200))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def icon(size=90) -> bytes:
    """A flat filled-circle icon: little detail beyond its outline."""
    image = Image.new("RGB", (size, size), "white")
    ImageDraw.Draw(image).ellipse((6, 6, size - 6, size - 6), fill=(30, 100, 200))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def pdf_pages(*pages) -> bytes:
    """Slide-shaped PDF; each page is ``(heading, body, [(Rect, png bytes), ...])``."""
    doc = fitz.open()
    for heading, body, pictures in pages:
        page = heading_page(doc, heading, body)
        for rect, data in pictures:
            page.insert_image(rect, stream=data)
    return tobytes(doc)


def reasons(document_id="lec", course_id=1) -> dict:
    return images_service.diagnostics(course_id, document_id)["skipped_by_reason"]


# --------------------------------------------------------------------------- 1, 2, 3: screening
def test_tiny_decorative_icons_are_skipped_without_vision_calls(client, auth, configure, vision):
    configure(**VISION_ON)
    upload(client, auth, "w.pdf", pdf_pages(
        ("Intro", "Welcome to the course.", [(fitz.Rect(40, 150, 60, 170), png(40, 40))])))
    assert vision.calls == []
    assert reasons() == {"below_minimum_dimensions": 1}
    report = images_service.diagnostics(1, "lec")
    assert report["stored"] == 0 and report["metrics"]["skipped_dimension"] == 1
    assert report["skipped"][0]["detail"].startswith("40x40")


def test_repeated_logos_are_deduplicated_and_cost_nothing(client, auth, configure, vision):
    configure(**VISION_ON)
    logo = icon(150)
    figure = png(400, 300, colour=(20, 160, 60))
    upload(client, auth, "w.pdf", pdf_pages(
        ("One", "First slide about enzymes.", [(fitz.Rect(10, 10, 90, 90), logo),
                                               (fitz.Rect(60, 150, 460, 450), figure)]),
        ("Two", "Second slide about enzymes.", [(fitz.Rect(10, 10, 90, 90), logo),
                                                (fitz.Rect(60, 150, 460, 450), figure)]),
        ("Three", "Third slide about enzymes.", [(fitz.Rect(10, 10, 90, 90), logo)]),
    ))
    # The logo (3 pages, small) is page furniture; the figure (2 pages) is kept once, the repeat recorded.
    assert reasons() == {"likely_decorative_icon": 3, "duplicate_image": 1}
    assert len(analyses(vision)) == 1                         # one figure, one request
    metrics = images_service.diagnostics(1, "lec")["metrics"]
    assert (metrics["discovered"], metrics["kept"], metrics["skipped_heuristic"],
            metrics["duplicates"], metrics["vision_sent"]) == (5, 1, 3, 1, 1)


def test_small_meaningful_diagrams_are_preserved():
    settings_sizes = (images_service.screen_image(chart(90)),            # small chart: many edges
                      images_service.screen_image(chart(150)))
    assert all(not isinstance(result, images_service.Skipped) for result in settings_sizes)
    flat = images_service.screen_image(icon(90))
    assert flat == images_service.Skipped("likely_decorative_icon", flat.detail) and "little detail" in flat.detail
    # Caption/alt-text evidence protects even a 50 px picture from the size rules.
    assert images_service.screen_image(png(50, 50), evidence=False).reason == "below_minimum_dimensions"
    assert not isinstance(images_service.screen_image(png(50, 50), evidence=True), images_service.Skipped)
    # ... but never an unreadable or flat one.
    assert images_service.screen_image(b"nope", evidence=True).reason == "unreadable_image"
    assert images_service.screen_image(images_service.Image.new("RGB", (200, 200), "white").tobytes(),
                                       evidence=True).reason == "unreadable_image"


def test_extreme_aspect_and_detail_free_images_are_skipped_but_thresholds_are_configurable(configure):
    banner = Image.new("RGB", (300, 20), (10, 50, 120))
    noisy = Image.effect_noise((300, 20), 80).convert("RGB")             # wide strip with real detail
    buffer = BytesIO()
    noisy.save(buffer, "PNG")
    assert images_service.screen_image(buffer.getvalue()).reason == "likely_decorative_icon"   # aspect 15
    configure(IMAGE_MAX_ASPECT="30", IMAGE_MIN_SIDE="10")
    assert not isinstance(images_service.screen_image(buffer.getvalue()), images_service.Skipped)
    configure(IMAGE_SKIP_BOTH_BELOW="400")
    assert images_service.screen_image(png(300, 200)).reason == "below_minimum_dimensions"
    assert banner.size == (300, 20)


def test_caption_evidence_keeps_a_small_picture_through_the_pipeline(client, auth, configure, vision):
    configure(**VISION_ON)
    doc = fitz.open()
    page = heading_page(doc, "Pathway", "The pathway has two steps.")
    page.insert_image(fitz.Rect(60, 200, 110, 250), stream=png(50, 50))
    page.insert_text((60, 270), "Figure 1: Two-step pathway", fontsize=11)
    upload(client, auth, "w.pdf", tobytes(doc))
    [entry] = images_service.diagnostics(1, "lec")["images"]
    assert entry["caption"] == "Figure 1: Two-step pathway" and entry["original_width"] == 50
    assert len(analyses(vision)) == 1


# --------------------------------------------------------------------------- 4: description reuse
def figure_pdf(colour=(20, 160, 60), heading="Pathway", caption: str | None = None) -> bytes:
    """One slide with one figure; ``caption`` adds a genuine caption line under it.

    Uncaptioned figures are only retained after a confident vision analysis
    (image_descriptions.decide_retention), so tests that run without a usable
    analysis use a captioned figure.
    """
    doc = fitz.open()
    page = heading_page(doc, heading, "The zymogenase pathway has eight steps.")
    page.insert_image(fitz.Rect(60, 150, 460, 450), stream=png(400, 300, colour=colour))
    if caption:
        page.insert_text((60, 470), caption, fontsize=11)
    return tobytes(doc)


CAPTION = "Figure 1: The zymogenase pathway"


def test_unchanged_pictures_reuse_their_description_in_the_same_and_other_documents(
        client, auth, configure, vision):
    configure(**VISION_ON)
    upload(client, auth, "a.pdf", figure_pdf(), document_id="doc-a")
    upload(client, auth, "a.pdf", figure_pdf(), document_id="doc-a")                 # reindex: reused
    assert len(analyses(vision)) == 1
    upload(client, auth, "b.pdf", figure_pdf(heading="Other deck"), document_id="doc-b")   # same picture
    assert len(analyses(vision)) == 1
    [entry] = images_service.diagnostics(1, "doc-b")["images"]
    assert entry["vision_source"] == "reused_from_other_document" and entry["description"]
    metrics = images_service.diagnostics(1, "doc-b")["metrics"]
    assert metrics["descriptions_reused"] == 1 and metrics["descriptions_reused_other_document"] == 1
    assert metrics["vision_sent"] == 0
    # Another course never reuses it (course isolation), and a changed picture is analysed again.
    upload(client, auth, "c.pdf", figure_pdf(), document_id="doc-c", course_id=2)
    assert len(analyses(vision)) == 2
    upload(client, auth, "a.pdf", figure_pdf(colour=(160, 20, 60)), document_id="doc-a")
    assert len(analyses(vision)) == 3


def test_invalid_stored_analyses_are_not_reused():
    from app.ingestion import image_descriptions as descriptions

    good = {"vision_status": "ok", "description": "A diagram.", "vision": "k"}
    assert descriptions._valid_analysis(good, "k")
    assert not descriptions._valid_analysis({**good, "description": ""}, "k")
    assert not descriptions._valid_analysis({**good, "vision_status": "failed"}, "k")
    assert not descriptions._valid_analysis(good, "other-model")


# --------------------------------------------------------------------------- 5, 6: Stage 1
def candidate(*, distance=None, score=None, methods=(), passage=None, **entry):
    base = {"image_id": "a" * 32, "vision_status": "ok", "classification": "educational",
            "description": "A diagram of crossover between two parents.", "heading": "Crossover"}
    return {"image_id": "a" * 32, "entry": {**base, **entry}, "distance": distance, "score": score,
            "methods": list(methods), "passage": passage, "sources": ["page"]}


def test_stage1_rejects_obvious_mismatches(configure):
    configure(RETRIEVAL_MAX_DISTANCE="0.4")                       # threshold 0.4, factor 1.3 -> 0.52
    far = candidate(distance=0.8, score=0.03, methods=["dense"])
    assert figure_relevance.prefilter("What is mutation?", far) == "far_semantic_match"
    low_ranked_page = candidate(passage=3)
    assert figure_relevance.prefilter("What is mutation?", low_ranked_page) == "unlinked_low_ranked_page"


def test_stage1_preserves_uncertain_candidates(configure):
    configure(RETRIEVAL_MAX_DISTANCE="0.4")
    # Near enough semantically, or a keyword hit, or word overlap: all continue.
    assert figure_relevance.prefilter("What is mutation?", candidate(distance=0.45, score=0.03, methods=["dense"])) is None
    assert figure_relevance.prefilter("What is mutation?", candidate(distance=0.9, score=0.03, methods=["dense", "keyword"])) is None
    assert figure_relevance.prefilter("Explain crossover", candidate(distance=0.9, score=0.03, methods=["dense"])) is None
    # A page candidate of a top passage keeps going even without overlap (synonyms are common) ...
    assert figure_relevance.prefilter("What is mutation?", candidate(passage=0)) is None
    # ... and so does one whose image is poorly described (nothing is known about its content).
    assert figure_relevance.prefilter("What is mutation?", candidate(passage=3, vision_status="failed", description="")) is None
    # With no calibrated threshold a far hit cannot be called far.
    configure(RETRIEVAL_MAX_DISTANCE="0")
    assert figure_relevance.prefilter("What is mutation?", candidate(distance=0.9, score=0.03, methods=["dense"])) is None


# --------------------------------------------------------------------------- 7, 8: Stages 2 and 3
def index_two_figures(client, auth, configure, vision):
    configure(**VISION_ON)
    vision.reply = UNDERSTANDING
    upload(client, auth, "w.pdf", figure_pdf())


def judge_calls(vision):
    return [call for call in vision.calls if call["kind"] == "judge"]


def test_stage2_approves_and_rejects_clear_cases_without_vision(client, auth, configure, vision,
                                                                stub_generation, figure_judge):
    index_two_figures(client, auth, configure, vision)
    stub_generation.answer = "The pathway has eight steps [S1].\n[IMG1]"
    body = ask(client, auth, QUESTION)
    assert len(body["images"]) == 1
    figure_judge.default = {"relevant": False, "relationship": "unrelated", "reason": "x", "confidence": 0.9}
    figure_relevance.clear_cache()
    body = ask(client, auth, QUESTION)
    assert "images" not in body
    assert judge_calls(vision) == []                                  # never needed the vision model
    counts = figure_relevance.metrics_snapshot()
    assert (counts["stage2_calls"], counts["stage2_approved"], counts["stage2_rejected"]) == (2, 1, 1)
    assert counts.get("stage3_calls", 0) == 0


def test_stage3_vision_is_used_only_for_ambiguous_text_verdicts(client, auth, configure, vision,
                                                                stub_generation, figure_judge):
    index_two_figures(client, auth, configure, vision)
    figure_judge.default = {"relevant": True, "relationship": "uncertain", "reason": "x", "confidence": 0.6}
    vision.judge = {"relevant": True, "relationship": "direct_illustration", "reason": "seen",
                    "confidence": 0.95, "description": "x"}
    stub_generation.answer = "The pathway has eight steps [S1].\n[IMG1]"
    body = ask(client, auth, QUESTION)
    assert len(judge_calls(vision)) == 1 and len(body["images"]) == 1    # text judge unsure -> vision decides
    assert "Question:" in judge_calls(vision)[0]["instructions"]
    assert judge_calls(vision)[0]["image"].startswith(b"\x89PNG")
    counts = figure_relevance.metrics_snapshot()
    assert (counts["stage2_escalated"], counts["stage3_calls"], counts["stage3_approved"]) == (1, 1, 1)

    # A supporting verdict between the minimum and the clear confidence is also verified visually.
    figure_relevance.clear_cache()
    figure_judge.default = {"relevant": True, "relationship": "supporting_evidence", "reason": "x",
                            "confidence": 0.75}
    vision.judge = {"relevant": False, "relationship": "contextual", "reason": "seen",
                    "confidence": 0.9, "description": "x"}
    body = ask(client, auth, QUESTION)
    assert len(judge_calls(vision)) == 2 and "images" not in body        # the image itself disagreed


def test_stage3_goes_straight_to_vision_when_there_is_no_usable_description(
        client, auth, configure, vision, stub_generation, figure_judge):
    configure(**VISION_ON)
    vision.error = None
    vision.reply = {**UNDERSTANDING, "classification": "uncertain"}      # analysis unusable for text judging
    upload(client, auth, "w.pdf", figure_pdf(caption=CAPTION))
    stub_generation.answer = "The pathway has eight steps [S1].\n[IMG1]"
    body = ask(client, auth, QUESTION)
    assert figure_judge.calls == []                                      # no text judge call at all
    assert len(judge_calls(vision)) == 1 and len(body["images"]) == 1
    assert figure_relevance.metrics_snapshot().get("stage2_calls", 0) == 0


def test_without_a_vision_model_an_ambiguous_verdict_follows_the_normal_rule(
        client, auth, stub_generation, figure_judge, vision):
    upload(client, auth, "w.pdf", figure_pdf(caption=CAPTION))
    figure_judge.default = {"relevant": True, "relationship": "supporting_evidence", "reason": "x",
                            "confidence": 0.75}                          # >= min, < clear, no vision model
    stub_generation.answer = "The pathway has eight steps [S1].\n[IMG1]"
    body = ask(client, auth, "Where is the zymogenase pathway described?")
    assert vision.calls == [] and len(body["images"]) == 1


# --------------------------------------------------------------------------- 9, 10, 11: cache
class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(figure_relevance.time, "monotonic", fake)
    return fake


def ask_in(client, auth, session="s1", question=QUESTION, **extra):
    return ask(client, auth, question, **({"session_id": session} if session else {}), **extra)


def test_same_session_reuses_the_verdict_for_twelve_hours(client, auth, stub_generation, figure_judge, clock):
    upload(client, auth, "w.pdf", figure_pdf(caption=CAPTION))
    ask_in(client, auth)
    assert len(figure_judge.calls) == 1
    clock.now += 11 * 3600
    ask_in(client, auth)                                                 # within 12 h: reused
    ask_in(client, auth, question="  what DOES the zymogenase pathway diagram show ")   # normalised
    assert len(figure_judge.calls) == 1
    counts = figure_relevance.metrics_snapshot()
    assert counts["cache_hits"] == 2 and counts["cache_misses"] == 1
    clock.now += 2 * 3600                                                # 13 h after the verdict
    ask_in(client, auth)
    assert len(figure_judge.calls) == 2


def test_cache_lifetime_is_capped_at_twelve_hours_and_configurable(client, auth, configure,
                                                                    stub_generation, figure_judge, clock):
    configure(RAG_FIGURE_CACHE_HOURS="48")                               # asked for more than the cap
    upload(client, auth, "w.pdf", figure_pdf(caption=CAPTION))
    ask_in(client, auth)
    clock.now += 13 * 3600
    ask_in(client, auth)
    assert len(figure_judge.calls) == 2
    configure(RAG_FIGURE_CACHE_HOURS="1")                                # configurable: now 1 hour
    ask_in(client, auth)                                                 # the 13 h verdict is fresh
    assert len(figure_judge.calls) == 2
    clock.now += 2 * 3600
    ask_in(client, auth)                                                 # 2 h old > 1 h
    assert len(figure_judge.calls) == 3
    configure(RAG_FIGURE_CACHE_HOURS="0")                                # off
    ask_in(client, auth)
    ask_in(client, auth)
    assert len(figure_judge.calls) == 5


def test_different_sessions_students_and_missing_sessions_never_share_verdicts(
        client, auth, stub_generation, figure_judge, clock):
    upload(client, auth, "w.pdf", figure_pdf(caption=CAPTION))
    ask_in(client, auth, session="s1")
    ask_in(client, auth, session="s2")                                   # another session
    ask_in(client, auth, session="s1", user_id=11)                       # another student, same session id
    assert len(figure_judge.calls) == 3
    ask_in(client, auth, session=None)
    ask_in(client, auth, session=None)                                   # no session: nothing cached
    assert len(figure_judge.calls) == 5
    ask_in(client, auth, session="s1")                                   # the first one is still cached
    assert len(figure_judge.calls) == 5


def test_cached_verdicts_are_scoped_to_the_course(client, auth, stub_generation, figure_judge):
    scope_a = (1, 10, "s1")
    scope_b = (2, 10, "s1")
    entry = {"vision": "k", "description": "d"}
    cand = {"image_id": "a" * 32, "entry": entry}
    one = figure_relevance._cache_key(scope_a, cand, QUESTION, "f")
    assert one != figure_relevance._cache_key(scope_b, cand, QUESTION, "f")
    assert one != figure_relevance._cache_key((1, 11, "s1"), cand, QUESTION, "f")
    assert one != figure_relevance._cache_key((1, 10, "s2"), cand, QUESTION, "f")


def test_model_prompt_image_context_and_wording_changes_invalidate_the_cache(
        client, auth, configure, vision, stub_generation, figure_judge, clock, monkeypatch):
    configure(**VISION_ON)
    upload(client, auth, "w.pdf", figure_pdf())
    ask_in(client, auth)
    ask_in(client, auth)
    assert len(figure_judge.calls) == 1
    ask_in(client, auth, question="Which steps does the zymogenase pathway diagram contain?")  # similar, not same
    assert len(figure_judge.calls) == 2
    ask_in(client, auth, model="another-chat-model")                     # chat model
    assert len(figure_judge.calls) == 3
    configure(MOODLE_RUNTIME_VISION_MODEL="vision-other")                # vision model (and its analyses)
    ask_in(client, auth)
    assert len(figure_judge.calls) == 4
    configure(RAG_FIGURE_MIN_CONFIDENCE="0.8")                           # thresholds
    ask_in(client, auth)
    assert len(figure_judge.calls) == 5
    real = figure_relevance._read_prompt                                 # prompt text
    monkeypatch.setattr(figure_relevance, "_read_prompt", lambda path: real(path) + " (edited)")
    ask_in(client, auth)
    assert len(figure_judge.calls) == 6
    monkeypatch.setattr(figure_relevance, "_read_prompt", real)
    ask_in(client, auth)                                                 # back to the earlier state: cached
    assert len(figure_judge.calls) == 6

    upload(client, auth, "w.pdf", figure_pdf(colour=(160, 20, 60)))      # a different picture version
    ask_in(client, auth)
    assert len(figure_judge.calls) == 7
    upload(client, auth, "w.pdf", pdf_pages(("Pathway", "A different text about the pathway.",
                                             [(fitz.Rect(60, 150, 460, 450), png(400, 300, colour=(160, 20, 60)))])))
    ask_in(client, auth)                                                 # same picture, new page text
    assert len(figure_judge.calls) == 8


# --------------------------------------------------------------------------- 12, 13: recovery
def sections_of(content: bytes):
    return extract_sections("w.pdf", content)


def test_ordinary_pages_do_not_trigger_recovery(client, auth, configure, vision):
    configure(**VISION_ON)
    doc = fitz.open()
    heading_page(doc, "Text only", "Plain explanation.\nWith several lines.")
    small = heading_page(doc, "Small decorations", "A bullet list and some rules.")
    for i in range(12):                                                  # bullets and small boxes
        small.draw_rect(fitz.Rect(50, 200 + 20 * i, 60, 210 + 20 * i), color=(0, 0, 0), fill=(0, 0, 0))
    framed = heading_page(doc, "Extracted figure", "A picture with a frame around it.")
    framed.insert_image(fitz.Rect(60, 150, 460, 450), stream=png(400, 300))
    for i in range(10):
        framed.draw_rect(fitz.Rect(58 - i, 148 - i, 462 + i, 452 + i), color=(0, 0, 0))   # covered by the picture
    upload(client, auth, "w.pdf", tobytes(doc))
    assert [c for c in vision.calls if c["kind"] == "regions"] == []
    metrics = images_service.diagnostics(1, "lec")["metrics"]
    assert (metrics["recovery_pages_considered"], metrics["recovery_pages_rendered"],
            metrics["recovery_pages_recovered"]) == (0, 0, 0)


def test_pages_with_likely_missing_figures_are_found_and_prioritised():
    doc = fitz.open()
    heading_page(doc, "Text only", "Plain explanation.")                                     # page 1
    one = heading_page(doc, "One flowchart", "A flowchart follows.")                         # page 2
    draw_flowchart(one)
    two = heading_page(doc, "Two flowcharts", "Two flowcharts follow.")                      # page 3
    draw_flowchart(two, x=60, y=200)
    draw_flowchart(two, x=500, y=200)
    caption = heading_page(doc, "Captioned", "Figure 3: the process, shown below.")          # page 4
    for col in range(2):                                                                     # a 2x2 grid: too few
        for row in range(2):                                                                 # paths for a cluster ...
            caption.draw_rect(fitz.Rect(100 + col * 110, 200 + row * 80, 100 + col * 110 + 90,
                                        200 + row * 80 + 60), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    content = tobytes(doc)
    pdf = fitz.open(stream=content, filetype="pdf")
    found = figure_recovery.candidate_pages(pdf, sections_of(content), set(), 8, 0.04)
    assert [item["page"] for item in found] == [3, 2, 4]                                     # page 1 never
    assert found[0]["reasons"] == ["figure_cluster"] and found[0]["score"] > found[1]["score"]
    assert found[2]["reasons"] == ["caption_without_image"]                                  # weaker evidence last
    # An unreadable picture on an otherwise ordinary page is evidence too.
    flagged = figure_recovery.candidate_pages(pdf, sections_of(content), {1}, 8, 0.04)
    assert [item["page"] for item in flagged][-1] == 1 or 1 in [item["page"] for item in flagged]
    assert [i["reasons"] for i in flagged if i["page"] == 1] == [["unreadable_image"]]


def test_the_recovery_page_limit_keeps_the_strongest_pages(client, auth, configure, vision):
    configure(VISION_RECOVERY_MAX_PAGES="1", **VISION_ON)
    vision.regions = [[100, 300, 500, 900]]
    doc = fitz.open()
    one = heading_page(doc, "One flowchart", "A flowchart follows.")
    draw_flowchart(one)
    two = heading_page(doc, "Two flowcharts", "Two flowcharts follow.")
    draw_flowchart(two, x=60, y=200)
    draw_flowchart(two, x=500, y=200)
    upload(client, auth, "w.pdf", tobytes(doc))
    assert len([c for c in vision.calls if c["kind"] == "regions"]) == 1
    [entry] = images_service.diagnostics(1, "lec")["images"]
    assert entry["page"] == 2 and entry["method"] == "vision_region"      # the page with the most drawn content
    metrics = images_service.diagnostics(1, "lec")["metrics"]
    assert (metrics["recovery_pages_considered"], metrics["recovery_pages_rendered"],
            metrics["recovery_pages_recovered"]) == (2, 1, 1)


# --------------------------------------------------------------------------- 6: metrics
def test_metrics_endpoint_and_per_document_diagnostics(client, auth, configure, vision, stub_generation,
                                                      figure_judge):
    configure(**VISION_ON)
    upload(client, auth, "w.pdf", figure_pdf())
    ask_in(client, auth)
    ask_in(client, auth)
    url = "/api/v1/document-images/metrics"
    assert client.get(url).status_code == 401
    counts = client.get(url, headers=auth).json()["figures"]
    assert counts["figure_candidates"] >= 1 and counts["stage2_calls"] == 1
    assert counts["cache_hits"] == 1 and counts["cache_misses"] == 1
    assert "zymogenase" not in json.dumps(counts)                          # counts only, no content
    report = client.get("/api/v1/document-images/diagnostics", headers=auth,
                        params={"course_id": 1, "document_id": "lec"}).json()
    assert {"discovered", "kept", "skipped_dimension", "skipped_heuristic", "duplicates",
            "vision_sent", "descriptions_reused"} <= set(report["metrics"])


def test_a_stray_caption_near_one_background_does_not_make_it_a_figure():
    from support.documents import occurrence

    pictures = [occurrence(i, 0, digest="bg", page_share=1.0, page=i, data=png(colour=(0, 90, 0)))
                for i in range(1, 5)]
    pictures[2]["caption"], pictures[2]["caption_evidence"] = "Graph 3-coloring problem:", True
    staged = images_service.stage_images(1, "doc", [{"page": 1, "text": "t", "images": pictures}],
                                         [{"chunk_index": 0, "image_refs": [1, 2, 3, 4]}])
    try:
        assert staged.entries == []
        assert [(r["reason"], r["count"]) for r in staged.skipped] == [("repeated_background", 4)]
    finally:
        images_service.discard_images(staged)


def test_a_repeated_captioned_figure_is_kept_once():
    from support.documents import occurrence

    pictures = [occurrence(i, 0, digest="fig", page_share=0.2, page=i, data=png(400, 300),
                           caption="Figure 1: Pathway") for i in range(1, 5)]
    for picture in pictures:
        picture["caption_evidence"] = True
    staged = images_service.stage_images(1, "doc", [{"page": 1, "text": "t", "images": pictures}],
                                         [{"chunk_index": 0, "image_refs": [1, 2, 3, 4]}])
    try:
        assert len(staged.entries) == 1 and staged.entries[0]["occurrences"] == 4
        assert [(r["reason"], r["count"]) for r in staged.skipped] == [("duplicate_image", 3)]
        assert staged.metrics["discovered"] == 4 and staged.metrics["duplicates"] == 3
    finally:
        images_service.discard_images(staged)
