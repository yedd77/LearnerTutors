"""Pass/fail rules of eval/run_regression.py and the shape of eval/regression_cases.json (offline)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_regression", ROOT / "eval" / "run_regression.py")
run_regression = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_regression)
judge = run_regression.judge

IN_SCOPE = {"category": "in_scope", "expected_file": "a.pdf", "expected_pages": [4]}


def test_in_scope_passes_on_the_expected_file_and_page():
    assert judge(IN_SCOPE, 200, {"sources": [{"filename": "a.pdf", "page": 4}]})[0] == "pass"


def test_in_scope_wrong_page_is_a_warning_and_wrong_file_a_failure():
    assert judge(IN_SCOPE, 200, {"sources": [{"filename": "a.pdf", "page": 9}]})[0] == "warn"
    assert judge(IN_SCOPE, 200, {"sources": [{"filename": "b.pdf", "page": 4}]})[0] == "fail"
    assert judge(IN_SCOPE, 200, {"sources": []})[0] == "fail"


def test_out_of_scope_and_cross_course_require_no_sources():
    for category in ("out_of_scope", "cross_course"):
        assert judge({"category": category}, 200, {"sources": []})[0] == "pass"
        assert judge({"category": category}, 200, {"sources": [{"filename": "a.pdf"}]})[0] == "fail"


def test_http_errors_fail():
    assert judge(IN_SCOPE, 502, {"detail": "openai returned HTTP 429."})[0] == "fail"


def test_cases_file_is_well_formed():
    cases = json.loads((ROOT / "eval" / "regression_cases.json").read_text(encoding="utf-8"))["cases"]
    assert len({c["id"] for c in cases}) == len(cases)
    docs = {p.name for p in (ROOT / "eval" / "test_docs").glob("*.pdf")}
    for case in cases:
        assert case["category"] in run_regression.CATEGORIES and len(case["question"]) >= 10
        if case["category"] == "in_scope":
            assert case["expected_file"] in docs
    assert {c["category"] for c in cases} == set(run_regression.CATEGORIES)
