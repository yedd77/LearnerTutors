"""API usage counting, vision-image preparation, embedding reuse and bounded vision concurrency.

Offline: provider models are fakes at the ``_chat_model`` factory (below the usage counter, so the
real counting boundary runs), embeddings HTTP is a fake ``requests.post``.
"""
import asyncio
from io import BytesIO
import json
import logging
import threading
import time

from langchain_core.messages import AIMessage
from PIL import Image, ImageDraw
import pytest

import app.providers.llm_provider as llm
from app.providers import api_usage
from app.ingestion import image_descriptions
from app.retrieval import vector_store
from app.ingestion import document_images as images_service
from app.providers import embedding_provider
from app.providers.llm_provider import ProviderError
from support.documents import ask, pdf_with_figure, png, upload
from support.vision import UNDERSTANDING, VISION_ON, ordered_page_pdf


# --------------------------------------------------------------------------- fakes
class FakeModel:
    """A chat model: ``script`` is a list of replies/exceptions consumed per request."""

    def __init__(self, script=None, usage=(120, 30), schema=None, structured=None):
        self.script = list(script or [])
        self.usage = usage
        self.schema = schema
        self.structured = structured
        self.requests = 0

    def _next(self, default):
        self.requests += 1
        item = self.script.pop(0) if self.script else default
        if isinstance(item, Exception):
            raise item
        message = AIMessage(content=item)
        if self.usage:
            message.usage_metadata = {"input_tokens": self.usage[0], "output_tokens": self.usage[1],
                                      "total_tokens": sum(self.usage)}
        return message

    def invoke(self, messages):
        return self._next("ok")

    async def ainvoke(self, messages):
        if self.schema is not None:
            self.requests += 1
            return self.schema(**self.structured) if self.structured else self.schema()
        return self._next("Answer [S1].")

    def with_structured_output(self, schema):
        clone = FakeModel(self.script, self.usage, schema, self.structured)
        return clone


@pytest.fixture(autouse=True)
def provider_keys(configure):
    """The fakes sit below the key check, so the providers need (fake) keys."""
    configure(OPENAI_API_KEY="sk-test-key", GEMINI_API_KEY="gem-test-key")


@pytest.fixture
def models(monkeypatch):
    """Route every provider call to ``models.make(provider, model)`` (default: a plain FakeModel)."""
    state = {"make": lambda provider, model: FakeModel(), "built": []}

    def fake_chat_model(provider, model, *, json_mode=False, settings=None):
        built = state["make"](provider, model)
        state["built"].append((provider, model, built))
        return built

    monkeypatch.setattr(llm, "_chat_model", fake_chat_model)

    class Handle:
        built = state["built"]

        @staticmethod
        def use(make):
            state["make"] = make

    return Handle


def run(tracker_args=("test", "1")):
    return api_usage.track(*tracker_args, log=False)


# --------------------------------------------------------------------------- counting
def test_successful_requests_are_counted_with_tokens_and_unknown_cost(models):
    with run() as tracker:
        llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "m1")
        llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "m1")
    data = api_usage.summary(tracker)
    assert data["requests"] == 2 and data["failed"] == 0 and data["retried"] == 0
    assert (data["input_tokens"], data["output_tokens"]) == (240, 60) and data["tokens_complete"]
    assert data["cost"] == "Unknown"                         # tokens known, price not configured


def test_cost_is_estimated_only_from_a_configured_price_and_complete_usage(models, monkeypatch):
    monkeypatch.setitem(api_usage.PRICES, ("openai", "priced"), (1.0, 2.0))   # USD per 1M tokens
    with run() as tracker:
        llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "priced")
    assert api_usage.summary(tracker)["cost"] == pytest.approx((120 * 1.0 + 30 * 2.0) / 1_000_000)
    # One response without token usage: the cost cannot be trusted, so it is not estimated.
    models.use(lambda provider, model: FakeModel(usage=None))
    with run() as tracker:
        llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "priced")
    data = api_usage.summary(tracker)
    assert data["input_tokens"] is None and data["cost"] == "Unknown" and not data["tokens_complete"]


def test_failed_requests_count_and_configuration_errors_do_not(models):
    models.use(lambda provider, model: FakeModel([RuntimeError("down")]))
    with run() as tracker:
        with pytest.raises(ProviderError):
            llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "m1")
        with pytest.raises(ProviderError):
            llm.describe_image(b"x", "d", "openai", "")      # no model: nothing was sent
    data = api_usage.summary(tracker)
    assert data["requests"] == 1 and data["failed"] == 1


def test_retries_are_counted_separately_and_honour_retry_after(models, monkeypatch):
    sleeps = []
    monkeypatch.setattr(image_descriptions.time, "sleep", sleeps.append)
    errors = [ProviderError("429", retryable=True, retry_after=12.0), ProviderError("503", retryable=True)]
    models.use(lambda provider, model: FakeModel(errors + ["done"]))
    # one model object per call in the real code: share the script through one instance
    shared = FakeModel(errors + ["done"])
    models.use(lambda provider, model: shared)
    with run() as tracker:
        image_descriptions.call_with_retries(
            lambda: llm.describe_image(b"\x89PNG", "describe", "ollama", "llava"), 2, "test")
    data = api_usage.summary(tracker)
    assert data["requests"] == 3 and data["failed"] == 2 and data["retried"] == 2
    assert sleeps[0] == 12.0 and sleeps[1] == 3.0            # Retry-After wins, then exponential backoff
    assert api_usage.summary(tracker)["by_operation"] == {"other": 3}


def test_a_rate_limit_response_exposes_retry_after(monkeypatch):
    class Response:
        status_code = 429
        text = "slow down"
        headers = {"retry-after": "7"}

    error = RuntimeError("rate limited")
    error.response = Response()
    wrapped = llm._langchain_error(error, "openai", llm._GENERATION)
    assert wrapped.retryable and wrapped.retry_after == 7.0


def test_different_providers_and_models_are_tracked_separately(models):
    with run() as tracker:
        llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "gpt-a")
        llm.generate_messages([{"role": "user", "content": "hi"}], "gemini", "gem-b")
        llm.generate_messages([{"role": "user", "content": "hi"}], "ollama", "qwen")
        llm.generate_messages([{"role": "user", "content": "hi"}], "ollama", "qwen")
    data = api_usage.summary(tracker)
    assert {key: line.requests for key, line in data["by_model"].items()} == {
        ("openai", "gpt-a"): 1, ("gemini", "gem-b"): 1, ("ollama", "qwen"): 2}
    assert data["costs"][("ollama", "qwen")] == 0.0           # local: free, not "Unknown"
    assert data["costs"][("openai", "gpt-a")] == "Unknown"
    text = api_usage.report(tracker)
    assert "ollama/qwen: 2 requests" in text and "$0 (local)" in text


def test_one_provider_request_is_counted_once_across_service_layers(models):
    models.use(lambda provider, model: FakeModel(structured={"relevant": True}))
    from app.retrieval.figure_relevance import FigureJudgement

    with run() as tracker:
        result = asyncio.run(llm.generate_structured(
            [{"role": "user", "content": "judge"}], FigureJudgement, "openai", "m1"))
    assert result.relevant is True
    assert api_usage.summary(tracker)["requests"] == 1       # structured wrapper + invoke layer: one request


def test_without_a_tracker_nothing_is_recorded_and_nothing_breaks(models):
    assert api_usage.current() is None
    assert llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "m1") == "ok"


def test_concurrent_indexing_jobs_keep_separate_reports():
    results = {}
    barrier = threading.Barrier(2)

    def job(name, count):
        with api_usage.track("index", name, f"{name}.pdf", log=False) as tracker:
            barrier.wait()
            for _ in range(count):
                api_usage.record_request("openai", "m", operation_name="vision_analysis")
                time.sleep(0.001)
            api_usage.note("descriptions_reused", count)
            results[name] = api_usage.summary(tracker)

    threads = [threading.Thread(target=job, args=("a", 3)), threading.Thread(target=job, args=("b", 7))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results["a"]["requests"] == 3 and results["b"]["requests"] == 7
    assert results["a"]["counts"] == {"descriptions_reused": 3}
    assert results["b"]["by_operation"] == {"vision_analysis": 7}


def test_concurrent_chat_requests_keep_separate_reports():
    async def chat(name, count):
        with api_usage.track("chat", name, log=False) as tracker:
            for _ in range(count):
                await api_usage.acounted("openai", "m", _ok)
                await asyncio.sleep(0)
            return api_usage.summary(tracker)

    async def main():
        return await asyncio.gather(chat("r1", 2), chat("r2", 5), chat("r3", 0))

    first, second, third = asyncio.run(main())
    assert (first["requests"], second["requests"], third["requests"]) == (2, 5, 0)


async def _ok():
    return AIMessage(content="x")


def test_worker_threads_use_the_jobs_tracker_when_bound():
    with run() as tracker:
        def work():
            api_usage.record_request("openai", "m")

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda call: call(), [api_usage.bind(work) for _ in range(5)]))
    assert api_usage.summary(tracker)["requests"] == 5


# --------------------------------------------------------------------------- embeddings boundary
def test_batched_embeddings_count_one_request_per_http_call(monkeypatch, configure):
    configure(OPENAI_API_KEY="sk-test")
    posts = []

    class Response:
        def __init__(self, count):
            self.count = count

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"index": i, "embedding": [0.1, 0.2]} for i in range(self.count)],
                    "usage": {"prompt_tokens": 40}}

    def fake_post(url, headers=None, json=None, timeout=None):
        posts.append(len(json["input"]))
        return Response(len(json["input"]))

    monkeypatch.setattr(embedding_provider.requests, "post", fake_post)
    with run() as tracker:
        vectors = embedding_provider.embed_texts([f"text {i}" for i in range(150)])
    assert len(vectors) == 150 and posts == [100, 50]
    data = api_usage.summary(tracker)
    assert data["requests"] == 2 and data["by_operation"] == {"embedding": 2}   # not 150
    assert data["input_tokens"] == 80 and data["tokens_complete"]


def test_a_failed_embedding_request_is_counted(monkeypatch, configure):
    configure(OPENAI_API_KEY="sk-test")

    def fake_post(*args, **kwargs):
        raise ConnectionError("down")

    monkeypatch.setattr(embedding_provider.requests, "post", fake_post)
    with run() as tracker:
        with pytest.raises(Exception):
            embedding_provider.embed_texts(["a"])
    data = api_usage.summary(tracker)
    assert data["requests"] == 1 and data["failed"] == 1


# --------------------------------------------------------------------------- end to end reports
def usage_reports(caplog, title):
    return [r.getMessage() for r in caplog.records if r.name == "app.usage" and title in r.getMessage()]


def vision_model(models, reply=UNDERSTANDING):
    models.use(lambda provider, model: FakeModel([json.dumps(reply)] * 20, usage=(300, 80)))


def test_indexing_report_counts_vision_requests_and_reused_descriptions(client, auth, configure, models,
                                                                        caplog):
    configure(MOODLE_RUNTIME_VISION_PROVIDER="gemini", MOODLE_RUNTIME_VISION_MODEL="vis-x")
    vision_model(models, {**UNDERSTANDING, "generated_caption": "A circular pathway diagram."})
    caplog.set_level(logging.INFO, logger="app.usage")
    upload(client, auth, "p.pdf", ordered_page_pdf())
    first = usage_reports(caplog, "DOCUMENT INDEXING USAGE")[-1]
    assert "Document: p.pdf (id lec)" in first
    assert "- Vision analysis: 1" in first and "- Context expansion: 0" in first
    assert "Total API requests: 1" in first and "gemini/vis-x: 1 requests" in first
    assert "Images discovered: 1" in first and "Images retained: 1" in first
    assert "Reused descriptions: 0" in first
    caplog.clear()
    upload(client, auth, "p.pdf", ordered_page_pdf())                # unchanged: nothing to pay for
    second = usage_reports(caplog, "DOCUMENT INDEXING USAGE")[-1]
    assert "Total API requests: 0" in second and "Reused descriptions: 1" in second
    [entry] = images_service._manifest(1, "lec")
    assert entry["generated_caption"] == "A circular pathway diagram."     # caption reused too
    for text in (first, second):
        assert "sk-" not in text and "Gamma" not in text            # no keys, no document text


def test_answer_report_separates_requests_and_counts_relevance_cache_hits(client, auth, models, caplog):
    answer_models = {"judge": {"relevant": True, "relationship": "direct_illustration",
                               "reason": "x", "confidence": 0.95}}

    def make(provider, model):
        from app.retrieval.figure_relevance import FigureJudgement

        class Model(FakeModel):
            def with_structured_output(self, schema):
                clone = Model(usage=self.usage, schema=schema,
                              structured=answer_models["judge"] if schema is FigureJudgement else None)
                return clone

            async def ainvoke(self, messages):
                if self.schema is not None:
                    return await super().ainvoke(messages)
                self.requests += 1
                message = AIMessage(content="The cycle regenerates oxaloacetate [S1].\n[IMG1]")
                message.usage_metadata = {"input_tokens": 200, "output_tokens": 20, "total_tokens": 220}
                return message
        return Model()

    models.use(make)
    upload(client, auth, "krebs.pdf", pdf_with_figure())
    caplog.set_level(logging.INFO, logger="app.usage")
    question = "How does the Krebs cycle release energy?"
    ask(client, auth, question, session_id="s1")
    first = usage_reports(caplog, "ANSWER USAGE")[-1]
    assert "- Answer generation: 1" in first and "- Text relevance judge: 1" in first
    assert "- Vision relevance judge: 0" in first and "Relevance cache hits: 0" in first
    assert "Total API requests: 2" in first and "openai/test-model: 2 requests" in first
    caplog.clear()
    ask(client, auth, question, session_id="s1")                     # same session: verdict cached
    second = usage_reports(caplog, "ANSWER USAGE")[-1]
    assert "- Text relevance judge: 0" in second and "Relevance cache hits: 1" in second
    assert "Total API requests: 1" in second                         # only the answer
    assert "Krebs" not in second                                     # the question is never logged


def test_a_failed_operation_logs_an_error_summary(models, caplog):
    caplog.set_level(logging.INFO, logger="app.usage")
    with pytest.raises(RuntimeError):
        with api_usage.track("index", "doc-9", "x.pdf"):
            api_usage.record_request("openai", "m", ok=False, operation_name="embedding")
            raise RuntimeError("secret detail")
    text = usage_reports(caplog, "DOCUMENT INDEXING USAGE")[-1]
    assert "Outcome: failed (RuntimeError)" in text and "Failed requests: 1" in text
    assert "secret detail" not in text


# --------------------------------------------------------------------------- image preparation
def photo(width=1800, height=1350) -> bytes:
    import random

    # Per-pixel random colour: far more colours than any diagram has (a stand-in for a photograph).
    data = random.Random(7).randbytes(width * height * 3)
    buffer = BytesIO()
    Image.frombytes("RGB", (width, height), data).save(buffer, "PNG")
    return buffer.getvalue()


def diagram(size=(1600, 1200), box=(500, 400, 1100, 800)) -> bytes:
    """White page with a small labelled flowchart in the middle (a wide flat margin)."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline="black", width=3)
    draw.text((box[0] + 20, box[1] + 20), "Step 1: mix", fill="black")
    draw.line((box[0] + 40, box[1] + 120, box[2] - 40, box[1] + 120), fill="black", width=2)
    draw.text((box[0] + 20, box[1] + 150), "Step 2: heat", fill="black")
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_photographs_are_scaled_and_sent_as_jpeg_with_fewer_tokens():
    data, info = image_descriptions.prepare_for_vision(photo())
    image = Image.open(BytesIO(data))
    assert info["kind"] == "photo" and data[:2] == b"\xff\xd8"
    assert max(image.size) == 1024 and abs(image.width / image.height - 1800 / 1350) < 0.01
    # OpenAI already scales large images down itself, so its token estimate is the same;
    # the saving is upload size (and tokens for providers that count by pixels).
    assert info["tokens_after"] <= info["tokens_before"] and info["bytes_after"] < info["bytes_before"] / 5


def test_diagrams_keep_full_resolution_lossless_and_only_lose_their_flat_margin():
    original = diagram()
    data, info = image_descriptions.prepare_for_vision(original)
    prepared = Image.open(BytesIO(data))
    source = Image.open(BytesIO(original)).convert("RGB")
    assert info["kind"] == "diagram" and data[:4] == b"\x89PNG" and prepared.mode == "RGB"
    assert prepared.width < source.width and prepared.height < source.height     # margin trimmed
    assert prepared.width >= 600 and prepared.height >= 400                      # content never cropped
    dark = lambda image: sum(1 for p in image.getdata() if sum(p) < 200)         # noqa: E731
    assert dark(prepared) == dark(source)                  # every line and label pixel is still there
    assert info["tokens_after"] <= info["tokens_before"]


def test_small_text_images_are_never_downscaled_or_upscaled():
    original = diagram(size=(420, 300), box=(40, 40, 380, 260))
    data, info = image_descriptions.prepare_for_vision(original)
    prepared = Image.open(BytesIO(data))
    assert prepared.size[0] <= 420 and prepared.size[1] <= 300
    assert prepared.size[0] >= 340 and prepared.size[1] >= 220                    # the figure is whole


def test_transparent_background_is_flattened_onto_white():
    image = Image.new("RGBA", (500, 400), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((100, 100, 400, 300), outline=(0, 0, 0, 255), width=4)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    data, _ = image_descriptions.prepare_for_vision(buffer.getvalue())
    prepared = Image.open(BytesIO(data))
    assert prepared.mode == "RGB" and prepared.getpixel((0, 0)) == (255, 255, 255)


def test_unreadable_image_bytes_fall_back_to_the_original():
    data, info = image_descriptions.prepare_for_vision(b"not an image")
    assert data == b"not an image" and info["kind"] == "unchanged"


def test_jpeg_images_are_sent_with_the_jpeg_media_type(monkeypatch):
    sent = []

    class Chat:
        def invoke(self, messages):
            sent.append(messages[0].content[1]["image_url"]["url"])
            return AIMessage(content="{}")

    monkeypatch.setattr(llm, "_chat_model", lambda *a, **k: Chat())
    data, _ = image_descriptions.prepare_for_vision(photo())
    llm.describe_image(data, "d", "openai", "vis")
    llm.describe_image(png(), "d", "openai", "vis")
    assert sent[0].startswith("data:image/jpeg;base64,") and sent[1].startswith("data:image/png;base64,")


# --------------------------------------------------------------------------- reuse of embeddings
def test_reindexing_an_unchanged_document_embeds_nothing(client, auth, fake_embeddings):
    upload(client, auth, "n.txt", b"Mitochondria produce ATP. " * 30, document_id="d1")
    first = len(fake_embeddings)
    assert first >= 1
    fake_embeddings.clear()
    upload(client, auth, "n.txt", b"Mitochondria produce ATP. " * 30, document_id="d1")
    assert fake_embeddings == []                                  # every vector reused


def test_a_changed_document_only_embeds_the_changed_chunks(client, auth, configure, fake_embeddings):
    configure(CHUNK_SIZE="200", CHUNK_OVERLAP="0")
    paragraphs = [f"Paragraph {i} about topic {i}. " + "Filler words. " * 10 for i in range(6)]
    upload(client, auth, "n.txt", "\n\n".join(paragraphs).encode(), document_id="d1")
    fake_embeddings.clear()
    paragraphs[3] = "A completely new paragraph about something else. " + "More filler. " * 10
    upload(client, auth, "n.txt", "\n\n".join(paragraphs).encode(), document_id="d1")
    embedded = [text for call in fake_embeddings for text in call["texts"]]
    assert 1 <= len(embedded) < len(paragraphs) and any("completely new" in t for t in embedded)


def test_identical_texts_in_one_batch_are_embedded_once(fake_embeddings):
    known: dict = {}
    vectors = vector_store._embed_reusing(["same", "other", "same", "same"], known)
    assert [t for call in fake_embeddings for t in call["texts"]] == ["same", "other"]
    assert vectors[0] == vectors[2] == vectors[3] and vectors[0] != vectors[1]
    fake_embeddings.clear()
    vector_store._embed_reusing(["same", "other"], known)         # next batch: nothing new
    assert fake_embeddings == []


def test_embeddings_are_never_reused_across_embedding_models(client, auth, configure, fake_embeddings):
    upload(client, auth, "n.txt", b"Mitochondria produce ATP. " * 30, document_id="d1")
    fake_embeddings.clear()
    configure(OPENAI_EMBED_MODEL="another-embedding-model")       # different vector space
    upload(client, auth, "n.txt", b"Mitochondria produce ATP. " * 30, document_id="d1")
    assert fake_embeddings, "a new embedding model must embed everything again"


def test_image_records_reuse_their_embedding_on_reindex(client, auth, configure, models, fake_embeddings):
    configure(**VISION_ON)
    vision_model(models)
    upload(client, auth, "p.pdf", ordered_page_pdf(caption="Figure 2: Pathway"))
    fake_embeddings.clear()
    upload(client, auth, "p.pdf", ordered_page_pdf(caption="Figure 2: Pathway"))
    image_texts = [t for call in fake_embeddings for t in call["texts"] if "Image type" in t]
    assert image_texts == []


# --------------------------------------------------------------------------- records of images
def test_pending_and_failed_images_never_enter_image_retrieval(client, auth, configure, models):
    configure(**VISION_ON)
    models.use(lambda provider, model: FakeModel([RuntimeError("down")] * 10))
    upload(client, auth, "p.pdf", ordered_page_pdf())             # uncaptioned + vision down: failed
    [entry] = images_service._manifest(1, "lec")
    assert entry["retention"] == images_service.FAILED
    assert vector_store.search_images(["pathway diagram"], 1, True, 5) == []
    configure(MOODLE_RUNTIME_VISION_PROVIDER="", MOODLE_RUNTIME_VISION_MODEL="")
    upload(client, auth, "p.pdf", ordered_page_pdf())             # no vision: pending
    assert images_service._manifest(1, "lec")[0]["retention"] == images_service.PENDING
    assert vector_store.search_images(["pathway diagram"], 1, True, 5) == []


def test_reindexing_a_changed_figure_leaves_no_stale_image_record(client, auth, configure, models):
    configure(**VISION_ON)
    vision_model(models)
    upload(client, auth, "p.pdf", ordered_page_pdf())
    [old] = vector_store.get_image_collection().get(where={"course_id": 1})["ids"]
    from support.vision import image_records

    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A different slide about enzymes.", fontsize=11)
    page.insert_image(fitz.Rect(72, 100, 272, 250), stream=png(300, 200, colour=(20, 90, 200)))
    data = doc.tobytes()
    doc.close()
    upload(client, auth, "p.pdf", data)
    ids = vector_store.get_image_collection().get(where={"course_id": 1})["ids"]
    assert len(ids) == 1 and ids != [old] and len(image_records()) == 1


# --------------------------------------------------------------------------- concurrency
def entries(count):
    return [{"image_id": f"{i:032x}", "page": i + 1, "caption": None, "heading": None,
             "text_before": "", "text_after": "", "content_hash": f"h{i}"} for i in range(count)]


def test_vision_requests_in_flight_never_exceed_the_global_limit(configure, monkeypatch):
    configure(**VISION_ON, VISION_CONCURRENCY="6", VISION_GLOBAL_CONCURRENCY="3")
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow(image, instructions, provider, model, settings=None, json_mode=False):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.03)
        with lock:
            state["now"] -= 1
        return json.dumps(UNDERSTANDING)

    monkeypatch.setattr(llm, "describe_image", slow)
    stats = image_descriptions.analyse_entries("doc", entries(10), lambda image_id: png(), previous={})
    assert stats["analysed"] == 10 and stats["calls"] == 10
    assert state["peak"] == 3                                     # 6 workers, but 3 slots in the process


def test_two_documents_share_the_global_vision_limit(configure, monkeypatch):
    configure(**VISION_ON, VISION_CONCURRENCY="4", VISION_GLOBAL_CONCURRENCY="2")
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow(image, instructions, provider, model, settings=None, json_mode=False):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.03)
        with lock:
            state["now"] -= 1
        return json.dumps(UNDERSTANDING)

    monkeypatch.setattr(llm, "describe_image", slow)
    threads = [threading.Thread(target=image_descriptions.analyse_entries,
                                args=(f"doc{n}", entries(5), lambda image_id: png()), kwargs={"previous": {}})
               for n in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert state["peak"] == 2


def test_waiting_for_a_vision_slot_is_measured(configure, monkeypatch):
    configure(**VISION_ON, VISION_CONCURRENCY="3", VISION_GLOBAL_CONCURRENCY="1")

    def slow(image, instructions, provider, model, settings=None, json_mode=False):
        time.sleep(0.02)
        return json.dumps(UNDERSTANDING)

    monkeypatch.setattr(llm, "describe_image", slow)
    with run() as tracker:
        image_descriptions.analyse_entries("doc", entries(4), lambda image_id: png(), previous={})
    data = api_usage.summary(tracker)
    assert data["counts"]["vision_slot_wait_ms"] > 0 and data["counts"]["vision_images_sent"] == 4
    assert data["counts"]["vision_image_tokens_est_after"] <= data["counts"]["vision_image_tokens_est_before"]
