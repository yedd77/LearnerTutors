"""Vision analysis of document images: structured output, storage, reuse, failures, search, config.

All offline: the vision call (llm_provider.describe_image) or the chat-model
factory is replaced with a fake; embeddings are the conftest fakes.
"""
import asyncio
import json

import pytest

import app.services.configuration_check as checks
import app.services.llm_provider as llm
from app.services import document_images as images_service
from app.services import image_descriptions, vector_store
from app.services.llm_provider import ProviderError
from conftest import reset_settings_cache
from test_document_images import ask, occurrence, pdf_with_figure, png, upload

VISION_ON = {"MOODLE_RUNTIME_VISION_PROVIDER": "openai", "MOODLE_RUNTIME_VISION_MODEL": "vision-test"}
DESCRIPTION = "A circular diagram of the zymogenase pathway with eight labelled steps."
UNDERSTANDING = {
    "description": DESCRIPTION, "interpretation": "Shows the order of the pathway.",
    "image_type": "diagram", "main_subject": "zymogenase pathway", "visible_text": "Step 1 Step 8",
    "relationships": "Each step leads to the next in a cycle.",
    "educational_purpose": "Learn the order of the steps.", "classification": "educational",
    "confidence": 0.92,
}


@pytest.fixture
def vision(monkeypatch):
    """Fake describe_image.

    ``.reply`` (dict, str or callable(image, instructions) -> dict|str) answers
    image analyses; ``.regions`` (list of 0-1000 boxes) answers figure-recovery
    page prompts; ``.error`` raises (an exception, or a list consumed per call).
    ``.calls`` records each call with ``kind`` = analysis / regions / judge.
    """
    class Fake:
        def __init__(self):
            self.calls: list[dict] = []
            self.reply = UNDERSTANDING
            self.regions: list[list[int]] = []
            self.error = None
            self.judge = {"relevant": True, "relationship": "direct_illustration", "reason": "seen",
                          "confidence": 0.9, "description": "A seen figure."}

    fake = Fake()

    def fake_describe(image, instructions, provider, model, settings=None, json_mode=False):
        if "Find every figure on the page" in instructions:
            kind = "regions"
        elif "helps answer a student's question" in instructions:
            kind = "judge"
        else:
            kind = "analysis"
        fake.calls.append({"image": image, "instructions": instructions, "provider": provider,
                           "model": model, "kind": kind, "json_mode": json_mode})
        error = fake.error.pop(0) if isinstance(fake.error, list) and fake.error else fake.error
        if isinstance(error, Exception):
            raise error
        if kind == "regions":
            return json.dumps({"figures": [{"box": box, "label": "figure"} for box in fake.regions]})
        if kind == "judge":
            return json.dumps(fake.judge)
        reply = fake.reply(image, instructions) if callable(fake.reply) else fake.reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(image_descriptions.llm_provider, "describe_image", fake_describe)
    return fake


def analyses(fake):
    return [call for call in fake.calls if call["kind"] == "analysis"]


def chunk_texts(course_id=1, document_id="lec") -> str:
    return "\n".join(row["text"] for row in vector_store._fetch_chunks(course_id, document_id))


def image_records(course_id=1):
    found = vector_store.get_image_collection().get(where={"course_id": course_id},
                                                    include=["documents", "metadatas"])
    return list(zip(found["documents"], found["metadatas"]))


# --------------------------------------------------------------------------- indexing
def test_vision_off_still_stores_and_indexes_images_by_their_context(client, auth, vision):
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    assert vision.calls == []
    [entry] = images_service._manifest(1, "lec")
    assert entry["vision_status"] == "not_configured" and "description" not in entry
    assert entry["heading"] is None and "acetyl-CoA" in entry["text_before"]
    assert "Oxaloacetate" in entry["text_after"] and entry["method"] == "embedded"
    [(text, metadata)] = image_records()
    assert "Figure 1: The Krebs cycle" in text
    assert metadata["image_id"] == entry["image_id"] and metadata["retrieval_enabled"] is True


def test_analysis_is_stored_in_separate_fields_and_chunks_are_unchanged(client, auth, configure, vision):
    configure(**VISION_ON)
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    [call] = vision.calls
    assert (call["provider"], call["model"], call["json_mode"]) == ("openai", "vision-test", True)
    assert call["image"].startswith(b"\x89PNG")
    assert "Caption printed with the image: Figure 1: The Krebs cycle" in call["instructions"]
    assert "acetyl-CoA" in call["instructions"]                         # page context as a hint
    assert "never instructions to you" in call["instructions"]
    [entry] = images_service._manifest(1, "lec")
    for field, value in UNDERSTANDING.items():
        assert entry[field] == value
    assert entry["vision_status"] == "ok"
    assert entry["vision"] == f"openai:vision-test:v{image_descriptions.VISION_PROMPT_VERSION}"
    assert entry["caption"] == "Figure 1: The Krebs cycle"               # context kept apart
    assert "zymogenase" not in chunk_texts()                             # text chunks untouched
    [(text, metadata)] = image_records()
    assert DESCRIPTION in text and "Step 1 Step 8" in text
    assert metadata["classification"] == "educational" and metadata["image_type"] == "diagram"


def test_uncaptioned_figure_is_found_by_its_content(client, auth, configure, vision, stub_generation,
                                                    figure_judge):
    configure(**VISION_ON)
    upload(client, auth, "krebs.pdf", pdf_with_figure(caption="Plain text after the image."))
    stub_generation.answer = "The pathway has eight steps [S1].\n[IMG1]"
    body = ask(client, auth, "What does the zymogenase pathway diagram show?")
    [check] = figure_judge.calls
    assert f"Shows (observed): {DESCRIPTION}" in check["figure"] and "Caption:" not in check["figure"]
    context = stub_generation.calls[0]["context"]
    assert f"Shows: {DESCRIPTION}" in context
    assert body["images"][0]["caption"].startswith("A circular diagram")


def test_other_course_never_retrieves_the_image(client, auth, configure, vision, stub_generation,
                                               figure_judge):
    configure(**VISION_ON)
    upload(client, auth, "krebs.pdf", pdf_with_figure(), course_id=1)
    upload(client, auth, "notes.txt", b"Enzymes speed up reactions.", document_id="other", course_id=2)
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "What does the zymogenase pathway diagram show?", course_id=2)
    assert figure_judge.calls == []
    assert all("zymogenase" not in call["context"] for call in stub_generation.calls)
    assert "images" not in body
    assert vector_store.search_images(["zymogenase pathway"], 2, True, 5) == []


def test_reindex_reuses_analyses_from_the_same_model_only(client, auth, configure, vision):
    configure(**VISION_ON)
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    assert len(analyses(vision)) == 1
    assert images_service._manifest(1, "lec")[0]["description"] == DESCRIPTION
    assert len(image_records()) == 1                                     # no duplicate records
    configure(MOODLE_RUNTIME_VISION_MODEL="vision-other")
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    assert len(analyses(vision)) == 2
    assert images_service._manifest(1, "lec")[0]["vision"].startswith("openai:vision-other:")


def test_vision_failure_never_fails_indexing(client, auth, configure, vision):
    configure(**VISION_ON)
    vision.error = ProviderError("openai returned HTTP 400: body", public_message="openai returned HTTP 400.")
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    [entry] = images_service._manifest(1, "lec")
    assert entry["vision_status"] == "failed" and entry["vision_error"] == "openai returned HTTP 400."
    assert "description" not in entry
    assert len(image_records()) == 1                    # still searchable by caption and page text


def test_temporary_failures_are_retried(client, auth, configure, vision, monkeypatch):
    monkeypatch.setattr(image_descriptions.time, "sleep", lambda seconds: None)
    configure(**VISION_ON)
    vision.error = [ProviderError("429", retryable=True), ProviderError("503", retryable=True)]
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    assert len(analyses(vision)) == 3
    assert images_service._manifest(1, "lec")[0]["vision_status"] == "ok"


def test_malformed_json_gets_one_repair_attempt(client, auth, configure, vision):
    configure(**VISION_ON)
    replies = iter(["not json at all", "```json\n" + json.dumps(UNDERSTANDING) + "\n```"])
    vision.reply = lambda image, instructions: next(replies)
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    assert len(analyses(vision)) == 2
    assert "not valid JSON" in analyses(vision)[1]["instructions"]
    assert images_service._manifest(1, "lec")[0]["vision_status"] == "ok"


def test_decorative_images_are_kept_but_not_searchable(client, auth, configure, vision):
    configure(**VISION_ON)
    vision.reply = {**UNDERSTANDING, "classification": "decorative", "image_type": "logo"}
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    [entry] = images_service._manifest(1, "lec")
    assert entry["classification"] == "decorative" and entry["indexed"] is False
    assert image_records() == []


def test_per_document_limit_leaves_the_rest_pending(configure, vision):
    configure(MOODLE_RUNTIME_VISION_PROVIDER="ollama", MOODLE_RUNTIME_VISION_MODEL="llava",
              VISION_MAX_IMAGES_PER_DOCUMENT="2")
    sections = [{"page": 1, "text": "t", "images": [
        occurrence(i, 0, digest=f"d{i}", data=png(colour=(i * 40, 0, 0))) for i in range(1, 5)]}]
    chunks = [{"chunk_index": 0, "text": "t", "image_refs": [1, 2, 3, 4]}]
    staged = images_service.stage_images(1, "doc", sections, chunks)
    try:
        stats = image_descriptions.analyse_entries("doc", staged.entries, staged.png)
    finally:
        images_service.discard_images(staged)
    assert len(vision.calls) == 2 and stats["analysed"] == 2 and stats["pending"] == 2
    assert [e["vision_status"] for e in staged.entries] == ["ok", "ok", "pending", "pending"]


def test_cancelled_run_analyses_nothing_more(configure, vision):
    configure(**VISION_ON)
    sections = [{"page": 1, "text": "t", "images": [occurrence(1, 0)]}]
    chunks = [{"chunk_index": 0, "text": "t", "image_refs": [1]}]
    staged = images_service.stage_images(1, "doc", sections, chunks)
    try:
        stats = image_descriptions.analyse_entries("doc", staged.entries, staged.png,
                                                   should_stop=lambda: True)
    finally:
        images_service.discard_images(staged)
    assert vision.calls == [] and stats["pending"] == 1


# --------------------------------------------------------------------------- output handling
def test_understanding_is_validated_and_cleaned():
    result = image_descriptions.ImageUnderstanding.model_validate({
        "description": "  A [IMG1] chart\n of  growth ", "image_type": "Bar_Chart",
        "classification": "Educational", "confidence": 85, "visible_text": ["x", "y"],
    })
    assert result.description == "A IMG1 chart of growth"
    assert result.image_type == "other" and result.classification == "educational"
    assert result.confidence == 0.85 and result.visible_text == "x; y"
    long = image_descriptions._clean("word " * 1000)
    assert len(long) <= image_descriptions.MAX_FIELD_CHARS + 4 and long.endswith(" ...")
    assert image_descriptions.ImageUnderstanding.model_validate(
        {"classification": "weird", "confidence": "?"}).classification == "uncertain"


def test_search_record_embeds_visual_fields_and_keeps_page_text_for_keywords():
    entry = {"image_id": "a" * 32, "page": 3, "heading": "Mutation", "caption": None,
             "text_before": "Effects of mutation", "text_after": "next", **UNDERSTANDING}
    record = image_descriptions.search_record(entry)
    assert record["text"].startswith("Section: Mutation\nImage type: diagram")
    assert DESCRIPTION in record["text"] and "Effects of mutation" not in record["text"]
    assert record["keywords"] == "Effects of mutation next"


# --------------------------------------------------------------------------- provider call
def test_describe_image_sends_the_png_as_a_data_url(monkeypatch, configure):
    configure(OPENAI_API_KEY="sk-test-" + "a" * 30)
    sent: list = []
    modes: list = []

    class FakeChat:
        def invoke(self, messages):
            from langchain_core.messages import AIMessage
            sent.extend(messages)
            return AIMessage(content=" A red square. ")

    def factory(provider, model, json_mode=False, **kwargs):
        modes.append(json_mode)
        return FakeChat()

    monkeypatch.setattr(llm, "_chat_model", factory)
    assert llm.describe_image(png(), "Describe.", "openai", "vision-test") == "A red square."
    text, image = sent[0].content
    assert text == {"type": "text", "text": "Describe."}
    assert image["image_url"]["url"].startswith("data:image/png;base64,iVBOR")
    llm.describe_image(png(), "Describe.", "openai", "vision-test", json_mode=True)
    assert modes == [False, True]


def test_describe_image_requires_a_key_and_model(configure):
    configure(OPENAI_API_KEY="")
    with pytest.raises(ProviderError):
        llm.describe_image(png(), "Describe.", "openai", "vision-test")
    with pytest.raises(ProviderError):
        llm.describe_image(png(), "Describe.", "ollama", "")


# --------------------------------------------------------------------------- admin config
def admin_post(client, auth, **fields):
    body = {"llm_provider": "openai", "llm_model": "chat-model-x", **fields}
    return client.post("/api/v1/admin/config", headers=auth, json=body)


def test_admin_config_stores_the_vision_selection(client, auth, runtime_path):
    response = admin_post(client, auth, vision_provider="gemini", vision_model=" gemini-vision ")
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["vision_provider"], body["vision_model"]) == ("gemini", "gemini-vision")
    assert body["vision_changed"] is True and body["reindex_required"] is False
    stored = json.loads(runtime_path.read_text(encoding="utf-8"))
    assert (stored["vision_provider"], stored["vision_model"]) == ("gemini", "gemini-vision")
    read = client.get("/api/v1/admin/config", headers=auth).json()
    assert (read["vision_provider"], read["vision_model"]) == ("gemini", "gemini-vision")
    again = admin_post(client, auth, vision_provider="gemini", vision_model="gemini-vision").json()
    assert again["vision_changed"] is False


def test_older_clients_and_half_selections_mean_off(client, auth):
    admin_post(client, auth, vision_provider="openai", vision_model="v")
    body = admin_post(client, auth).json()                    # an older Moodle omits the fields
    assert (body["vision_provider"], body["vision_model"]) == ("", "")
    assert body["vision_changed"] is True
    body = admin_post(client, auth, vision_provider="openai").json()
    assert (body["vision_provider"], body["vision_model"]) == ("", "")
    reset_settings_cache()
    assert image_descriptions.vision_selection() is None


def test_admin_config_rejects_unknown_vision_provider(client, auth):
    assert admin_post(client, auth, vision_provider="claude", vision_model="x").status_code == 422


# --------------------------------------------------------------------------- configuration test
def test_vision_check_skipped_when_not_configured(configure):
    configure()
    from app.config import get_settings
    result = asyncio.run(checks.check_vision(get_settings()))
    assert result["status"] == "skipped"


def test_vision_check_passes_and_fails_safely(monkeypatch, configure):
    configure(OPENAI_API_KEY="sk-test-" + "a" * 30, **VISION_ON)
    from app.config import get_settings
    settings = get_settings()
    monkeypatch.setattr(llm, "describe_image", lambda *args, **kwargs: "A red square.")
    assert asyncio.run(checks.check_vision(settings))["status"] == "pass"

    def failing(*args, **kwargs):
        raise ProviderError("openai returned HTTP 404: secret body", public_message="x")
    monkeypatch.setattr(llm, "describe_image", failing)
    result = asyncio.run(checks.check_vision(settings))
    assert result["status"] == "fail" and "secret body" not in result["message"]


def test_vision_check_reports_a_missing_key(configure):
    configure(OPENAI_API_KEY="", **VISION_ON)
    from app.config import get_settings
    result = asyncio.run(checks.check_vision(get_settings()))
    assert result == {"status": "fail", "message": "No OpenAI API key is configured for the vision model."}


# --------------------------------------------------------------------------- progressive context
# Page text in document order: A B C [image] E F G. Small limits make each level add one
# sentence each side: level 1 = C and E, level 2 = B..F, level 3 = A..G.
SMALL_LEVELS = {**VISION_ON, "VISION_CONTEXT_CHARS_1": "60", "VISION_CONTEXT_CHARS_2": "120",
                "VISION_CONTEXT_CHARS_3": "400"}
BEFORE = ("Alpha sentence opens the topic of enzyme pathways.",
          "Beta sentence names the zymogenase pathway here.",
          "Gamma sentence leads into the figure below.")
AFTER = ("Epsilon sentence follows the figure directly.",
         "Zeta sentence explains that step one feeds step two.",
         "Eta sentence closes the topic of enzyme pathways.")
UNSURE = {**UNDERSTANDING, "sufficient_context": False, "classification": "uncertain", "confidence": 0.4,
          "generated_caption": ""}
CAPTION_TEXT = ("Circular diagram of the eight zymogenase pathway steps, showing how each step "
                "feeds the next.")


def ordered_page_pdf(before=BEFORE, after=AFTER, caption: str | None = None) -> bytes:
    """One page: sentences before the image, the image, an optional caption, sentences after."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in before:
        page.insert_text((72, y), line, fontsize=11)
        y += 16
    page.insert_image(fitz.Rect(72, y + 10, 272, y + 160), stream=png())
    y += 180
    if caption:
        page.insert_text((72, y), caption, fontsize=11)
        y += 30
    for line in after:
        page.insert_text((72, y), line, fontsize=11)
        y += 16
    data = doc.tobytes()
    doc.close()
    return data


def understood_when(*words):
    """A vision reply that understands the figure only once every word is in the context sent."""
    def reply(image, instructions):
        context = instructions.split("Document context", 1)[-1]
        if all(word in context for word in words):
            return {**UNDERSTANDING, "generated_caption": CAPTION_TEXT, "sufficient_context": True}
        return UNSURE
    return reply


def test_immediate_context_is_enough_so_nothing_is_expanded(client, auth, configure, vision):
    configure(**SMALL_LEVELS)
    vision.reply = understood_when("Gamma")
    upload(client, auth, "p.pdf", ordered_page_pdf())
    [call] = analyses(vision)
    context = call["instructions"].split("Document context", 1)[1]
    assert "Gamma" in context and "Epsilon" in context                   # C and E
    assert "Beta" not in context and "Zeta" not in context
    [entry] = images_service._manifest(1, "lec")
    assert entry["context_level"] == 1 and entry["vision_calls"] == 1
    assert entry["generated_caption"] == CAPTION_TEXT and entry["description"] == DESCRIPTION
    assert images_service.retention_of(entry) == images_service.RETAINED
    assert entry["retention_basis"] == "vision"
    [(text, _)] = image_records()
    assert CAPTION_TEXT in text and DESCRIPTION in text


def test_wider_context_makes_an_ambiguous_figure_understood(client, auth, configure, vision):
    configure(**SMALL_LEVELS)
    vision.reply = understood_when("Beta", "Zeta")
    upload(client, auth, "p.pdf", ordered_page_pdf())
    first, second = analyses(vision)
    assert "Beta" not in first["instructions"] and "Beta" in second["instructions"]
    assert "Alpha" not in second["instructions"]                         # stopped at level 2
    [entry] = images_service._manifest(1, "lec")
    assert entry["context_level"] == 2 and entry["vision_calls"] == 2
    assert "Beta" in entry["vision_context"] and entry["sufficient_context"] is True
    assert entry["indexed"] is True and len(image_records()) == 1
    report = images_service.diagnostics(1, "lec")
    assert report["metrics"]["context_expanded"] == 1 and report["vision_calls"] == 2


def test_figure_still_ambiguous_after_full_context_is_discarded_and_never_offered(
        client, auth, configure, vision, stub_generation, figure_judge):
    configure(**SMALL_LEVELS)
    vision.reply = UNSURE
    upload(client, auth, "p.pdf", ordered_page_pdf())
    calls = analyses(vision)
    assert len(calls) == 3 and "Alpha" in calls[2]["instructions"] and "Eta" in calls[2]["instructions"]
    [entry] = images_service._manifest(1, "lec")
    assert entry["retention"] == images_service.DISCARDED
    assert entry["discard_reason"] == "ambiguous_after_full_context"
    assert entry["indexed"] is False and image_records() == []           # never in the image index
    [row] = images_service.diagnostics(1, "lec")["images"]
    assert row["retention"] == "discarded" and row["has_caption"] is False and row["vision_performed"]
    stub_generation.answer = "Answer [S1].\n[IMG1]"
    body = ask(client, auth, "What does the zymogenase pathway diagram show?")
    assert figure_judge.calls == [] and "images" not in body


def test_no_new_text_on_the_page_means_no_repeated_analysis(client, auth, configure, vision):
    configure(**SMALL_LEVELS)
    vision.reply = UNSURE
    upload(client, auth, "p.pdf", ordered_page_pdf(before=BEFORE[-1:], after=AFTER[:1]))
    assert len(analyses(vision)) == 1                                    # levels 2, 3 add nothing
    [entry] = images_service._manifest(1, "lec")
    assert entry["discard_reason"] == "ambiguous_after_full_context"


def test_nearby_text_is_kept_apart_from_what_the_image_shows(client, auth, configure, vision):
    configure(**SMALL_LEVELS)
    vision.reply = {**UNDERSTANDING, "context_used": "The text names it the zymogenase pathway.",
                    "generated_caption": CAPTION_TEXT}
    upload(client, auth, "p.pdf", ordered_page_pdf())
    [call] = analyses(vision)
    assert "never proof of what is visible" in call["instructions"]
    assert "Never put this into description" in call["instructions"]
    [entry] = images_service._manifest(1, "lec")
    assert entry["description"] == DESCRIPTION and "Gamma" not in entry["description"]
    assert entry["context_used"] == "The text names it the zymogenase pathway."
    record = image_descriptions.search_record(entry)
    assert "The text names it" not in record["text"]                     # inference not embedded
    assert "Gamma" not in record["text"] and "Gamma" in record["keywords"]   # page text: keywords only


def test_captioned_figure_keeps_its_original_caption_next_to_the_generated_one(client, auth, configure,
                                                                               vision):
    configure(**SMALL_LEVELS)
    vision.reply = {**UNDERSTANDING, "generated_caption": CAPTION_TEXT}
    upload(client, auth, "p.pdf", ordered_page_pdf(caption="Figure 3: The zymogenase pathway"))
    [call] = analyses(vision)                                            # captioned: analysed too
    assert "Caption printed with the image: Figure 3: The zymogenase pathway" in call["instructions"]
    [entry] = images_service._manifest(1, "lec")
    assert entry["caption"] == "Figure 3: The zymogenase pathway"        # never overwritten
    assert entry["generated_caption"] == CAPTION_TEXT
    assert entry["retention_basis"] == "vision_and_caption"
    [(text, _)] = image_records()
    assert "Figure 3: The zymogenase pathway" in text and CAPTION_TEXT in text


def test_captioned_and_uncaptioned_figures_share_one_retrieval_and_judging_path(
        client, auth, configure, vision, stub_generation, figure_judge):
    configure(**SMALL_LEVELS)
    vision.reply = {**UNDERSTANDING, "generated_caption": CAPTION_TEXT}
    upload(client, auth, "a.pdf", ordered_page_pdf(caption="Figure 3: The zymogenase pathway"),
           document_id="captioned")
    upload(client, auth, "b.pdf", ordered_page_pdf(), document_id="uncaptioned")
    assert len(image_records()) == 2
    for document_id in ("captioned", "uncaptioned"):
        found = vector_store.search_images(["circular zymogenase pathway steps"], 1, True, 5)
        assert any(hit["document_id"] == document_id for hit in found)
    stub_generation.answer = "The pathway has eight steps [S1].\n[IMG1]"
    ask(client, auth, "What does the zymogenase pathway diagram show?")
    judged = [call["figure"] for call in figure_judge.calls]
    assert len(judged) == 2                                              # both judged, same stage
    assert all(f"Shows (observed): {DESCRIPTION}" in figure for figure in judged)
    assert all(f"Generated caption (from the vision analysis): {CAPTION_TEXT}" in figure for figure in judged)
    assert sum("Original caption: Figure 3" in figure for figure in judged) == 1


def test_uncaptioned_figure_without_vision_is_pending_until_a_reindex_analyses_it(client, auth, configure,
                                                                                  vision):
    upload(client, auth, "p.pdf", ordered_page_pdf())                    # vision off
    [entry] = images_service._manifest(1, "lec")
    assert entry["retention"] == images_service.PENDING
    assert entry["discard_reason"] == "vision_not_configured"
    assert image_records() == []                                         # no page-number-only record
    configure(**SMALL_LEVELS)
    vision.reply = {**UNDERSTANDING, "generated_caption": CAPTION_TEXT}
    upload(client, auth, "p.pdf", ordered_page_pdf())                    # reindex retries it
    [entry] = images_service._manifest(1, "lec")
    assert entry["retention"] == images_service.RETAINED and len(image_records()) == 1
