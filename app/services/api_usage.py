"""Count the external API requests of one indexing job or one chat request, and log a summary.

Every actual request to a provider (chat, vision, embeddings, image generation) is
recorded once, at the provider boundary (``llm_provider``, ``embedding_provider``,
``illustrations``), never in the service layers above, so one request is never
counted twice. A failed request counts, and every retry counts as another request.
Cache hits, reused descriptions or embeddings and all local work count as zero.

A ``Tracker`` belongs to one job or request through a ``ContextVar``, so
concurrent jobs and chat requests keep separate statistics. Threads started
inside a job must be given the context (``bind``). Without a tracker nothing is
recorded and nothing changes.

Tokens are reported only when the provider response exposes them. Cost is
estimated only from ``PRICES`` (provider, model -> USD per million input/output
tokens), which is empty by default: no price is invented, the cost is "Unknown".
Ollama runs locally and is reported as free. No prompt, answer, key or user text
is ever recorded; only counts, provider/model names and durations.
"""
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Any, Callable

logger = logging.getLogger("app.usage")

# (provider, model) -> (USD per 1M input tokens, USD per 1M output tokens). Add a row to
# get cost estimates for a model; models without a row report "Unknown".
PRICES: dict[tuple[str, str], tuple[float, float]] = {}
FREE_PROVIDERS = ("ollama",)

_tracker: ContextVar["Tracker | None"] = ContextVar("api_usage_tracker", default=None)
_operation: ContextVar[str] = ContextVar("api_usage_operation", default="other")
_retry: ContextVar[bool] = ContextVar("api_usage_retry", default=False)

OPERATION_NAMES = {
    "vision_analysis": "Vision analysis", "context_expansion": "Context expansion",
    "pdf_recovery_vision": "PDF recovery vision", "embedding": "Embeddings",
    "answer_generation": "Answer generation", "figure_text_judge": "Text relevance judge",
    "figure_vision_judge": "Vision relevance judge", "image_generation": "Image generation",
    "other": "Other LLM/vision",
}
INDEX_ORDER = ("vision_analysis", "context_expansion", "pdf_recovery_vision", "embedding")
ANSWER_ORDER = ("answer_generation", "figure_text_judge", "figure_vision_judge", "embedding")


@dataclass
class Line:
    """Requests of one operation on one provider and model."""
    requests: int = 0
    failed: int = 0
    retried: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    with_usage: int = 0           # requests whose response reported token usage


class Tracker:
    """The statistics of one job or request."""

    def __init__(self, kind: str, ident: str, label: str = ""):
        self.kind, self.id, self.label = kind, str(ident), label
        self.lines: dict[tuple[str, str, str], Line] = {}
        self.counts: Counter = Counter()
        self.stages: dict[str, float] = {}
        self.extra: dict[str, Any] = {}
        self.outcome = "ok"
        self.started = time.perf_counter()
        self._lock = threading.Lock()

    def record(self, operation: str, provider: str, model: str, *, ok: bool, retry: bool,
               usage: tuple[int, int] | None) -> None:
        with self._lock:
            line = self.lines.setdefault((operation, provider or "unknown", model or "unknown"), Line())
            line.requests += 1
            line.failed += 0 if ok else 1
            line.retried += 1 if retry else 0
            if usage is not None:
                line.input_tokens += usage[0]
                line.output_tokens += usage[1]
                line.with_usage += 1

    def total_requests(self) -> int:
        with self._lock:
            return sum(line.requests for line in self.lines.values())

    def by_operation(self) -> dict[str, int]:
        with self._lock:
            totals: Counter = Counter()
            for (operation, _, _), line in self.lines.items():
                totals[operation] += line.requests
            return dict(totals)


# --------------------------------------------------------------------------- scope
def current() -> Tracker | None:
    return _tracker.get()


@contextmanager
def track(kind: str, ident: str, label: str = "", *, log: bool = True):
    """Collect the requests made inside the block; log the summary when it ends."""
    tracker = Tracker(kind, ident, label)
    token = _tracker.set(tracker)
    try:
        yield tracker
    except BaseException as exc:
        tracker.outcome = f"failed ({getattr(exc, 'status_code', None) or type(exc).__name__})"
        raise
    finally:
        _tracker.reset(token)
        if log:
            try:
                logger.info("%s", report(tracker))
            except Exception:                      # reporting must never break the job
                logger.exception("usage.report_failed kind=%s id=%s", kind, ident)


def bind(fn: Callable) -> Callable:
    """``fn`` that runs in the caller's context (for thread pools and executors).

    Each bound callable is for one call at a time (a context cannot be entered by two
    threads at once): bind once per task, in the submitting thread.
    """
    context = copy_context()
    return lambda *args, **kwargs: context.run(fn, *args, **kwargs)


@contextmanager
def operation(name: str):
    """Label the requests made inside the block (``OPERATION_NAMES`` keys)."""
    token = _operation.set(name)
    try:
        yield
    finally:
        _operation.reset(token)


@contextmanager
def retrying():
    """The next recorded request is a retry of an earlier one."""
    token = _retry.set(True)
    try:
        yield
    finally:
        _retry.reset(token)


def note(name: str, amount: int = 1) -> None:
    """Count something that cost no request (a cache hit, a reused description...)."""
    tracker = _tracker.get()
    if tracker is not None and amount:
        with tracker._lock:
            tracker.counts[name] += amount


def set_extra(**values: Any) -> None:
    tracker = _tracker.get()
    if tracker is not None:
        tracker.extra.update(values)


@contextmanager
def stage(name: str):
    """Add the block's duration to the tracker's stage totals."""
    started = time.perf_counter()
    try:
        yield
    finally:
        tracker = _tracker.get()
        if tracker is not None:
            with tracker._lock:
                tracker.stages[name] = tracker.stages.get(name, 0.0) + (time.perf_counter() - started)


# --------------------------------------------------------------------------- recording
def usage_from(result: Any) -> tuple[int, int] | None:
    """``(input, output)`` tokens when the response exposes them (LangChain ``usage_metadata``)."""
    meta = getattr(result, "usage_metadata", None)
    if not isinstance(meta, dict):
        return None
    try:
        return int(meta["input_tokens"]), int(meta["output_tokens"])
    except (KeyError, TypeError, ValueError):
        return None


def record_request(provider: str, model: str, *, ok: bool = True,
                   usage: tuple[int, int] | None = None, operation_name: str | None = None) -> None:
    """Record one actual provider request (call once per request, at the provider boundary)."""
    retry = _retry.get()
    if retry:
        _retry.set(False)
    tracker = _tracker.get()
    if tracker is not None:
        tracker.record(operation_name or _operation.get(), provider, model, ok=ok, retry=retry, usage=usage)


def counted(provider: str, model: str, call: Callable[[], Any], *,
            usage: Callable[[Any], tuple[int, int] | None] = usage_from) -> Any:
    """Run ``call`` (one provider request) and record it, failed or not."""
    try:
        result = call()
    except BaseException:
        record_request(provider, model, ok=False)
        raise
    record_request(provider, model, usage=usage(result))
    return result


async def acounted(provider: str, model: str, call: Callable[[], Any], *,
                   usage: Callable[[Any], tuple[int, int] | None] = usage_from) -> Any:
    """Async ``counted``; ``call`` returns the awaitable of one provider request."""
    try:
        result = await call()
    except BaseException:
        record_request(provider, model, ok=False)
        raise
    record_request(provider, model, usage=usage(result))
    return result


def maybe_retry(attempt: int):
    """``retrying()`` for attempts after the first, else a no-op context."""
    return retrying() if attempt else nullcontext()


# --------------------------------------------------------------------------- report
def cost_of(provider: str, model: str, line: Line) -> float | str:
    """Estimated USD for a line, 0.0 for a local provider, else "Unknown"."""
    if provider in FREE_PROVIDERS:
        return 0.0
    price = PRICES.get((provider, model))
    if price is None or line.with_usage != line.requests or not line.requests:
        return "Unknown"                       # no price, or some requests did not report tokens
    return (line.input_tokens * price[0] + line.output_tokens * price[1]) / 1_000_000


def summary(tracker: Tracker) -> dict:
    """The tracker as plain data (what ``report`` prints), for tests and benchmarks."""
    with tracker._lock:
        lines = {key: Line(**vars(line)) for key, line in tracker.lines.items()}
        counts = dict(tracker.counts)
        stages = dict(tracker.stages)
    by_operation: Counter = Counter()
    by_model: dict[tuple[str, str], Line] = {}
    for (operation_name, provider, model), line in lines.items():
        by_operation[operation_name] += line.requests
        merged = by_model.setdefault((provider, model), Line())
        for field_name in vars(line):
            setattr(merged, field_name, getattr(merged, field_name) + getattr(line, field_name))
    total = Line()
    for line in lines.values():
        for field_name in vars(line):
            setattr(total, field_name, getattr(total, field_name) + getattr(line, field_name))
    costs = {key: cost_of(key[0], key[1], line) for key, line in by_model.items()}
    known = [c for c in costs.values() if c != "Unknown"]
    return {
        "requests": total.requests, "failed": total.failed, "retried": total.retried,
        "by_operation": dict(by_operation), "by_model": by_model, "costs": costs,
        "input_tokens": total.input_tokens if total.with_usage else None,
        "output_tokens": total.output_tokens if total.with_usage else None,
        "tokens_complete": bool(total.requests) and total.with_usage == total.requests,
        "cost": (sum(known) if known and len(known) == len(costs) else "Unknown"),
        "counts": counts, "stages": stages, "extra": dict(tracker.extra),
        "duration": time.perf_counter() - tracker.started,
    }


def _tokens(line: Line) -> str:
    if not line.with_usage:
        return "tokens unknown"
    text = f"tokens in={line.input_tokens} out={line.output_tokens}"
    return text if line.with_usage == line.requests else f"{text} (reported by {line.with_usage} of {line.requests})"


def _money(value: float | str) -> str:
    return value if isinstance(value, str) else ("$0 (local)" if value == 0 else f"${value:.4f}")


def report(tracker: Tracker) -> str:
    """The readable summary (counts and names only; no prompts, answers or user text)."""
    data = summary(tracker)
    indexing = tracker.kind != "chat"
    order = INDEX_ORDER if indexing else ANSWER_ORDER
    operations = data["by_operation"]
    names = [*order, *sorted(name for name in operations if name not in order)]
    counts, extra = data["counts"], data["extra"]
    out = ["DOCUMENT INDEXING USAGE" if indexing else "ANSWER USAGE"]
    if indexing:
        out.append(f"Document: {tracker.label or '?'} (id {tracker.id})")
        if tracker.extra.get("job_id"):
            out.append(f"Job: {tracker.extra['job_id']}")
    else:
        out.append(f"Request ID: {tracker.id}")
    out.append(f"Outcome: {tracker.outcome}")
    if indexing and "images_discovered" in extra:
        out += ["", f"Images discovered: {extra.get('images_discovered', 0)}",
                f"Images processed: {extra.get('images_processed', 0)}",
                f"Images retained: {extra.get('images_retained', 0)}",
                f"Images discarded: {extra.get('images_discarded', 0)}"]
    out += ["", "API REQUESTS:"]
    for name in names:
        if name in order or operations.get(name):
            out.append(f"- {OPERATION_NAMES.get(name, name)}: {operations.get(name, 0)}")
    out += [f"- Failed requests: {data['failed']}", f"- Retried requests: {data['retried']}", ""]
    if indexing:
        out += [f"Reused descriptions: {counts.get('descriptions_reused', 0)}",
                f"Reused embeddings: {counts.get('embeddings_reused', 0)}",
                f"Skipped images (no API call): {extra.get('images_skipped', 0)}"]
    else:
        out += [f"Cache hits: {counts.get('relevance_cache_hits', 0) + counts.get('other_cache_hits', 0)}",
                f"- Relevance cache hits: {counts.get('relevance_cache_hits', 0)}",
                f"- Other cached results reused: {counts.get('other_cache_hits', 0)}"]
    out += [f"Total API requests: {data['requests']}", ""]
    for (provider, model), line in sorted(data["by_model"].items()):
        out.append(f"{provider}/{model}: {line.requests} requests, {line.failed} failed, "
                   f"{line.retried} retried, {_tokens(line)}, est. cost {_money(data['costs'][(provider, model)])}")
    if data["by_model"]:
        tokens = ("unknown" if data["input_tokens"] is None else
                  f"in={data['input_tokens']} out={data['output_tokens']}"
                  + ("" if data["tokens_complete"] else " (partial)"))
        out.append(f"Tokens: {tokens}; estimated cost: {_money(data['cost'])}")
    stages = ", ".join(f"{name}={seconds:.2f}s" for name, seconds in data["stages"].items())
    out.append(f"Duration: {data['duration']:.2f}s" + (f" ({stages})" if stages else ""))
    return "\n".join(out)
