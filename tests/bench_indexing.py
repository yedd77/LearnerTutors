"""Reproducible indexing benchmark with fake providers (no network, no paid calls).

Not collected by the normal test run. Run it explicitly, in any checkout:

    python -m pytest tests/bench_indexing.py -s -q -p no:cacheprovider

It prints ``BENCH {json}`` lines. Requests, tokens and bytes are counted by the fakes themselves
(not by the application), so the same script measures the code before and after an optimisation.
Token numbers are the benchmark's estimates (OpenAI "high detail" image tiling, 4 characters per
text token), not provider-reported usage. Latencies are simulated (``VISION_LATENCY`` etc.).
"""
from io import BytesIO
import json
import threading
import time

import fitz
from langchain_core.messages import AIMessage
from PIL import Image, ImageDraw
import pytest

import app.providers.llm_provider as llm
from app.ingestion import document_images as images_service
from app.ingestion import image_descriptions, index_jobs
from app.retrieval import vector_store
from support.documents import png, upload
from support.vision import UNDERSTANDING, VISION_ON, vision  # noqa: F401  (fixtures)
from support.jobs import wait_done

VISION_LATENCY = 0.12
EMBED_LATENCY = 0.05
DETAIL = "DETAIL: the horizontal axis of the graph is time in seconds."


def tokens_of_image(data: bytes) -> int:
    image = Image.open(BytesIO(data))
    width, height = image.size
    scale = min(1.0, 2048 / max(width, height))
    width, height = width * scale, height * scale
    scale = min(1.0, 768 / max(min(width, height), 1))
    width, height = width * scale, height * scale
    return 85 + 170 * (-(-int(width) // 512)) * (-(-int(height) // 512))


def flowchart(seed: int) -> bytes:
    image = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(image)
    for i in range(4):
        x = 60 + i * 170
        draw.rectangle((x, 200 + seed * 7, x + 120, 300 + seed * 7), outline="black", width=3)
        draw.text((x + 10, 240 + seed * 7), f"Step {i + 1}", fill="black")
        if i:
            draw.line((x - 50, 250 + seed * 7, x, 250 + seed * 7), fill="black", width=3)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def noisy_photo() -> bytes:
    import random

    buffer = BytesIO()
    Image.frombytes("RGB", (1800, 1350), random.Random(3).randbytes(1800 * 1350 * 3)).save(buffer, "PNG")
    return buffer.getvalue()


def crest() -> bytes:
    image = Image.new("RGB", (150, 150), "white")
    ImageDraw.Draw(image).ellipse((10, 10, 140, 140), fill=(30, 100, 200))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def workload_pdf() -> bytes:
    """12 pages, ~40 chunks; 5 content figures (one needs wider context, one is a photo, one is
    captioned) and a crest that repeats on three pages."""
    doc = fitz.open()
    figures = {2: ("Flowchart A", flowchart(1), None), 4: ("Flowchart B", flowchart(2), None),
               6: ("Graph C", flowchart(3), None), 8: ("Photo D", noisy_photo(), None),
               10: ("Chart E", flowchart(4), "Figure 5: Chart E overview")}
    for number in range(1, 13):
        page = doc.new_page(width=960, height=540)
        page.insert_text((40, 50), figures.get(number, (f"Topic {number}",))[0], fontsize=26)
        y = 90
        for line in range(4):
            page.insert_text((40, y), (f"Paragraph {line} of {figures.get(number, (f'Topic {number}',))[0]}: enzymes bind substrates "
                                       f"and lower activation energy in step {line}."), fontsize=11)
            y += 16
        if number == 6:                                          # the wider context only has the detail
            for filler in range(9):                              # about 900 characters before the detail
                page.insert_text((40, y), f"Sentence {filler}. " + "Filler text about the graph. " * 3, fontsize=9)
                y += 11
            page.insert_text((40, 520), DETAIL, fontsize=9)
        if number in figures:
            page.insert_image(fitz.Rect(300, 140, 600, 365), stream=figures[number][1])
            if figures[number][2]:
                page.insert_text((300, 385), figures[number][2], fontsize=11)
        if number <= 3:
            page.insert_image(fitz.Rect(880, 10, 940, 70), stream=crest())
    data = doc.tobytes()
    doc.close()
    return data


class Meter:
    """Counts what the fake providers receive."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.vision = 0
        self.expansion = 0
        self.embed_calls = 0
        self.embed_texts = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.image_bytes = 0
        self.image_tokens = 0

    def snapshot(self) -> dict:
        return {"vision_requests": self.vision, "unsure_answers_that_trigger_expansion": self.expansion,
                "embedding_requests": self.embed_calls, "embedded_texts": self.embed_texts,
                "total_requests": self.vision + self.embed_calls,
                "input_tokens_est": self.in_tokens, "output_tokens_est": self.out_tokens,
                "image_bytes_sent": self.image_bytes, "image_tokens_est": self.image_tokens}


@pytest.fixture
def meter(monkeypatch):
    meter = Meter()

    class Chat:
        def __init__(self, json_mode):
            self.json_mode = json_mode

        def invoke(self, messages):
            content = messages[0].content
            text = next(part["text"] for part in content if part["type"] == "text")
            url = next(part["image_url"]["url"] for part in content if part["type"] == "image_url")
            import base64

            image = base64.b64decode(url.split(",", 1)[1])
            time.sleep(VISION_LATENCY)
            context = text.split("Document context", 1)[-1]
            understood = not ("Graph C" in context and DETAIL not in context)
            reply = dict(UNDERSTANDING) if understood else {
                **UNDERSTANDING, "sufficient_context": False, "classification": "uncertain", "confidence": 0.4}
            reply["generated_caption"] = "A diagram of an enzyme pathway." if understood else ""
            body = json.dumps(reply)
            with meter.lock:
                meter.vision += 1
                if not understood:
                    meter.expansion += 1                        # an unsure answer triggers one wider request
                meter.in_tokens += tokens_of_image(image) + len(text) // 4
                meter.out_tokens += len(body) // 4
                meter.image_bytes += len(image)
                meter.image_tokens += tokens_of_image(image)
            return AIMessage(content=body)

    monkeypatch.setattr(llm, "_chat_model", lambda provider, model, *, json_mode=False, settings=None: Chat(json_mode))

    def fake_embed(texts, task_type="RETRIEVAL_DOCUMENT"):
        time.sleep(EMBED_LATENCY)
        with meter.lock:
            meter.embed_calls += 1
            meter.embed_texts += len(texts)
            meter.in_tokens += sum(len(t) for t in texts) // 4
        from conftest import fake_vector

        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(vector_store, "embed_texts", fake_embed)
    return meter


@pytest.fixture(autouse=True)
def keys(configure):
    configure(OPENAI_API_KEY="sk-bench", MOODLE_RUNTIME_VISION_PROVIDER="openai",
              MOODLE_RUNTIME_VISION_MODEL="vision-bench", CHUNK_SIZE="400", CHUNK_OVERLAP="0",
              MAX_CHUNKS="500", MAX_UPLOAD_MB="20")


def index_in_background(client, auth, document_id="lec", data=None):
    """Queue the background job; return (seconds until text is searchable, seconds until all done)."""
    data = data or workload_pdf()
    started = time.perf_counter()
    response = client.post("/api/v1/documents/index-jobs", headers=auth,
                           files={"file": ("workload.pdf", data, "application/pdf")},
                           data={"document_id": document_id, "course_id": "1", "owner_id": "10",
                                 "visibility": "course"})
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    ready = wait_done(client, auth, job_id, timeout=120)
    assert ready["status"] == "ready"
    text_ready = time.perf_counter() - started
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        report = images_service.diagnostics(1, document_id) or {}
        pending = report.get("retention", {}).get("pending", 0)
        if not pending and not index_jobs.active_runs(document_id):
            break
        time.sleep(0.02)
    return text_ready, time.perf_counter() - started


def emit(name, **values):
    print("BENCH " + json.dumps({"scenario": name, **values}, sort_keys=True))


def test_bench_first_upload_and_reupload(client, auth, meter):
    text_ready, done = index_in_background(client, auth)
    first = meter.snapshot()
    report = images_service.diagnostics(1, "lec")
    emit("first_upload", seconds_until_text_searchable=round(text_ready, 2),
         seconds_until_everything_done=round(done, 2), images_discovered=report["metrics"].get("discovered"),
         images_retained=report["retention"].get("retained", 0), **first)
    meter.reset()
    text_ready, done = index_in_background(client, auth)
    emit("reupload_unchanged", seconds_until_text_searchable=round(text_ready, 2),
         seconds_until_everything_done=round(done, 2), **meter.snapshot())


@pytest.mark.parametrize("concurrency", [2, 4, 6])
def test_bench_vision_concurrency(configure, meter, concurrency):
    configure(VISION_CONCURRENCY=str(concurrency), VISION_GLOBAL_CONCURRENCY="8")   # global: ignored before
    entries = [{"image_id": f"{i:032x}", "page": i + 1, "caption": None, "heading": None,
                "text_before": "", "text_after": "", "content_hash": f"h{i}"} for i in range(12)]
    started = time.perf_counter()
    stats = image_descriptions.analyse_entries("doc", entries, lambda image_id: png(), previous={})
    emit("vision_concurrency", concurrency=concurrency, images=12, requests=stats["calls"],
         seconds=round(time.perf_counter() - started, 2),
         average_seconds_per_image=round((time.perf_counter() - started) / 12, 3))
