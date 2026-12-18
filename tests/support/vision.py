"""Fake vision analysis (the ``vision`` fixture) and helpers for stored image records."""
import json

import pytest

from app.ingestion import image_descriptions
from app.retrieval import vector_store
from support.documents import png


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


def image_records(course_id=1):
    found = vector_store.get_image_collection().get(where={"course_id": course_id},
                                                    include=["documents", "metadatas"])
    return list(zip(found["documents"], found["metadatas"]))


BEFORE = ("Alpha sentence opens the topic of enzyme pathways.",
          "Beta sentence names the zymogenase pathway here.",
          "Gamma sentence leads into the figure below.")


AFTER = ("Epsilon sentence follows the figure directly.",
         "Zeta sentence explains that step one feeds step two.",
         "Eta sentence closes the topic of enzyme pathways.")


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
