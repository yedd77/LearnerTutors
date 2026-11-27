"""Retrieval regression check: run eval/regression_cases.json against the running backend.

Unlike the RAGAS pipeline (generated in-scope questions, LLM-judged scores), these
are hand-written cases with pass/fail rules that need no judge model:

* in_scope     - the answer cites ``expected_file`` (and one of ``expected_pages``
                 when given; a wrong page is reported as a warning, not a failure).
* out_of_scope - no sources are returned (the backend answers "not in the course
                 materials" or replies conversationally).
* cross_course - an in-scope question asked in ``--empty-course-id`` (a course
                 with no documents) returns no sources.

Run it before and after a chunking, retrieval or prompt change and compare.
Index eval/test_docs/ into ``--course-id`` first.

Cost: every case is a real chat request (one query embedding plus up to 4 LLM
calls with the selected provider). 19 cases ~ 19 chat requests; with OpenAI or
Gemini selected that uses paid API credit. Use --limit for a trial run.

Usage:
    python eval/run_regression.py --course-id 2 --empty-course-id 999 --user-id 10
Writes eval/results/regression_<UTC timestamp>.json and exits 1 if any case fails.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests  # noqa: E402

from app.config import get_settings  # noqa: E402

CASES = PROJECT_ROOT / "eval" / "regression_cases.json"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
CATEGORIES = ("in_scope", "out_of_scope", "cross_course")


def load_env() -> None:
    """Load the repository .env if python-dotenv is installed (RAG_API_KEY etc.)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass


def parse_args() -> argparse.Namespace:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--base-url", default=os.getenv("RAG_BASE_URL", s.tunnel_url))
    p.add_argument("--course-id", type=int, default=os.getenv("RAG_COURSE_ID"),
                   help="Course with eval/test_docs indexed")
    p.add_argument("--empty-course-id", type=int, default=os.getenv("RAG_EMPTY_COURSE_ID"),
                   help="A course id with no indexed documents (for cross_course cases)")
    p.add_argument("--user-id", type=int, default=os.getenv("RAG_USER_ID"))
    p.add_argument("--provider", choices=["openai", "gemini", "ollama"], default=s.llm_provider or None,
                   help="Generation provider (default: the one selected in Moodle)")
    p.add_argument("--model", default=s.llm_model or None,
                   help="Generation model (default: the one selected in Moodle)")
    p.add_argument("--category", choices=CATEGORIES, action="append",
                   help="Only these categories (repeatable)")
    p.add_argument("--limit", type=int, default=None, help="Only the first N selected cases")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--delay", type=float, default=1.0, help="Pause between requests, seconds")
    args = p.parse_args()
    args.api_key = os.getenv("RAG_API_KEY")
    missing = [name for name, value in (("RAG_API_KEY (environment or .env)", args.api_key),
                                        ("--course-id", args.course_id), ("--user-id", args.user_id),
                                        ("--provider/--model", args.provider and args.model))
               if not value]
    if missing:
        p.error("missing: " + ", ".join(missing))
    return args


def judge(case: dict, status: int, body: dict) -> tuple[str, str]:
    """Return ``(verdict, note)``; verdict is pass, warn or fail."""
    if status != 200:
        return "fail", f"HTTP {status}: {str(body.get('detail', ''))[:200]}"
    sources = body.get("sources") or []
    if case["category"] in ("out_of_scope", "cross_course"):
        if sources:
            files = sorted({src.get("filename", "?") for src in sources})
            return "fail", f"expected no sources, got {len(sources)} from {files}"
        return "pass", "no sources"
    cited = [src for src in sources if src.get("filename") == case["expected_file"]]
    if not cited:
        files = sorted({src.get("filename", "?") for src in sources}) or ["no sources"]
        return "fail", f"expected {case['expected_file']}, got {files}"
    pages = case.get("expected_pages")
    if pages and not any(src.get("page") in pages for src in cited):
        return "warn", f"right file, pages {sorted({src.get('page') for src in cited})} not in {pages}"
    return "pass", f"cited {case['expected_file']}"


def main() -> int:
    load_env()
    args = parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    if args.category:
        cases = [c for c in cases if c["category"] in args.category]
    if args.empty_course_id is None:
        skipped = [c["id"] for c in cases if c["category"] == "cross_course"]
        if skipped:
            print(f"Skipping cross_course cases (no --empty-course-id): {skipped}")
        cases = [c for c in cases if c["category"] != "cross_course"]
    cases = cases[:args.limit] if args.limit else cases
    print(f"Running {len(cases)} cases against {args.base_url} with {args.provider}/{args.model}")

    url = args.base_url.rstrip("/") + "/api/v1/chat"
    headers = {"X-RAG-API-Key": args.api_key, "Content-Type": "application/json",
               "X-Tunnel-Skip-AntiPhishing-Page": "true"}
    session = requests.Session()
    results = []
    for i, case in enumerate(cases, 1):
        course = args.empty_course_id if case["category"] == "cross_course" else args.course_id
        payload = {"question": case["question"], "course_id": course, "user_id": args.user_id,
                   "provider": args.provider, "model": args.model}
        started = time.perf_counter()
        try:
            response = session.post(url, json=payload, headers=headers, timeout=args.timeout)
            status = response.status_code
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        except (requests.RequestException, ValueError) as exc:
            status, body = 0, {"detail": type(exc).__name__}
        verdict, note = judge(case, status, body)
        latency = round(time.perf_counter() - started, 2)
        print(f"[{i}/{len(cases)}] {verdict.upper():4} {case['id']:8} {latency:6.1f}s  {note}")
        results.append({**case, "course_id": course, "verdict": verdict, "note": note,
                        "http_status": status, "latency_s": latency,
                        "sources": [{"filename": s.get("filename"), "page": s.get("page")}
                                    for s in body.get("sources") or []]})
        if i < len(cases):
            time.sleep(args.delay)

    summary = {category: {v: sum(1 for r in results if r["category"] == category and r["verdict"] == v)
                          for v in ("pass", "warn", "fail")}
               for category in CATEGORIES if any(r["category"] == category for r in results)}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"regression_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps({"provider": args.provider, "model": args.model, "course_id": args.course_id,
                               "summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSummary: {json.dumps(summary)}\nSaved {out}")
    return 1 if any(r["verdict"] == "fail" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
