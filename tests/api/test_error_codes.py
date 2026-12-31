"""Error codes on API errors: registry, response shape, classification and no leaked internals."""
import errno
import re
from pathlib import Path

import chromadb
import pytest
from chromadb import errors as chroma_errors
from fastapi.testclient import TestClient

import app.api.documents as documents_api
import app.retrieval.vector_store as vs
from app.common import errors
from app.common.errors import AppError, code_for_exception
from app.main import app as fastapi_app
from app.providers import llm_provider
from app.providers.embedding_provider import EmbeddingError
from app.providers.llm_provider import ProviderError
from helpers import chat_body, index_text

APP_DIR = Path(__file__).resolve().parents[2] / "app"
CHAT = "/api/v1/chat"
INDEX = "/api/v1/documents/index"
TEXT = "Photosynthesis converts light energy into chemical energy in chloroplasts."


def upload(client, auth, *, name="bio.txt", content=TEXT.encode(), **extra):
    data = {"document_id": "doc-1", "course_id": "1", "owner_id": "10", "visibility": "course"}
    data.update({k: str(v) for k, v in extra.items()})
    return client.post(INDEX, headers=auth, files={"file": (name, content, "text/plain")}, data=data)


def assert_coded(response, full_code: str, origin: str = "Backend"):
    """The error body keeps ``detail`` and adds code, display text and the request id."""
    body = response.json()
    assert response.status_code == int(full_code.rsplit("-", 1)[1])
    assert body["code"] == full_code
    assert body["display"] == f"{origin} returned error code {full_code}"
    assert body["request_id"] and body["request_id"] == response.headers["X-Request-ID"]
    return body


# --------------------------------------------------------------------------- registry
def test_registry_codes_are_well_formed_with_valid_statuses():
    for code, entry in errors.CODES.items():
        assert errors.CODE_FORMAT.match(code) and entry.code == code
        assert entry.status is None or 100 <= entry.status <= 599
    # Every A subsystem has every shared cause, so A0003 and A0103 both mean "rate limit".
    for sub in errors.PROVIDER_SUBSYSTEMS:
        for cause in errors.PROVIDER_CAUSES:
            assert f"A{sub}{cause}" in errors.CODES


def test_display_names_the_origin():
    assert errors.display("B0303-413") == "Backend returned error code B0303-413"
    assert errors.display("A0003-502") == "AI provider returned error code A0003-502"
    assert errors.display("C0001") == "Moodle returned error code C0001"


def test_unregistered_code_is_a_bug():
    with pytest.raises(KeyError):
        AppError("B4242")


def test_no_raise_site_uses_a_bare_http_exception():
    """Every API error goes through AppError, so none falls back to B9999."""
    offenders = [f"{path.relative_to(APP_DIR)}:{number}"
                 for path in APP_DIR.rglob("*.py")
                 for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
                 if re.search(r"raise\s+HTTPException\(", line)]
    assert offenders == []


def test_every_code_used_in_the_app_is_registered():
    used = set()
    for path in APP_DIR.rglob("*.py"):
        used |= set(re.findall(r"AppError\(\s*\"([A-Z]\d{4})\"", path.read_text(encoding="utf-8")))
    assert used and used <= set(errors.CODES)


# --------------------------------------------------------------------------- response shape
def test_auth_error_has_a_code_and_the_same_detail(client):
    response = client.post(CHAT, json=chat_body("hi"))
    body = assert_coded(response, "B0002-401")
    assert body["detail"] == "Invalid or missing API key."


def test_upload_error_keeps_its_message(client, auth):
    body = assert_coded(upload(client, auth, name="virus.exe"), "B0301-415")
    assert body["detail"] == "Unsupported file type."


def test_parse_error_code_comes_from_the_parser(client, auth):
    body = assert_coded(upload(client, auth, content=b"   \n "), "B0308-422")
    assert body["detail"].startswith("No extractable text found")


def test_request_validation_keeps_fastapis_detail_list(client, auth):
    body = assert_coded(client.post(CHAT, headers=auth, json={"course_id": 1}), "B0201-422")
    assert isinstance(body["detail"], list) and body["detail"][0]["type"] == "missing"


def test_unknown_tool_is_b0202(client, auth, stub_generation):
    response = client.post(CHAT, headers=auth, json=chat_body("hi", tool_id="nope"))
    assert "Unsupported tool_id" in assert_coded(response, "B0202-422")["detail"]


def test_unhandled_exception_returns_a_coded_json_500():
    def boom():
        raise RuntimeError("internal secret")

    fastapi_app.add_api_route("/__test_boom", boom)
    try:
        response = TestClient(fastapi_app, raise_server_exceptions=False).get("/__test_boom")
    finally:
        fastapi_app.router.routes.pop()
    assert response.status_code == 500
    assert response.json()["code"] == "B9999-500" and "secret" not in response.text


# --------------------------------------------------------------------------- AI provider codes
class _Upstream(Exception):
    def __init__(self, status):
        super().__init__("upstream body sk-secret")
        self.status_code = status


@pytest.mark.parametrize("status, cause", [(401, "01"), (403, "01"), (404, "02"), (429, "03"),
                                           (503, "04"), (400, "99")])
def test_provider_status_becomes_the_cause(status, cause):
    error = llm_provider._langchain_error(_Upstream(status), "openai", llm_provider._CHAT)
    assert error.app_code == f"A00{cause}"
    structured = llm_provider._langchain_error(_Upstream(status), "openai", llm_provider._STRUCTURED)
    assert structured.app_code == f"A04{cause}"


def test_connection_failure_is_cause_05():
    error = llm_provider._langchain_error(TimeoutError("slow"), "gemini", llm_provider._CHAT)
    assert error.app_code == "A0005"


def test_provider_selection_codes(configure):
    configure(OPENAI_API_KEY="")
    with pytest.raises(ProviderError) as unsupported:
        llm_provider._resolve("nonesuch", "m", llm_provider._CHAT)
    assert unsupported.value.app_code == "A0008"
    with pytest.raises(ProviderError) as missing_model:
        llm_provider._resolve("openai", "  ", llm_provider._STRUCTURED)
    assert missing_model.value.app_code == "A0409"
    with pytest.raises(ProviderError) as missing_key:
        llm_provider._resolve("openai", "gpt-x", llm_provider._CHAT)
    assert missing_key.value.app_code == "A0010"


def test_chat_provider_error_returns_its_code(client, auth, stub_generation):
    index_text("bio", "Photosynthesis converts light energy into chemical energy.")
    stub_generation.error = ProviderError("openai returned HTTP 429: secret body", cause="03",
                                          public_message="openai returned HTTP 429.")
    response = client.post(CHAT, headers=auth, json=chat_body("What is photosynthesis?"))
    body = assert_coded(response, "A0003-502", origin="AI provider")
    assert body["detail"] == "openai returned HTTP 429." and "secret" not in response.text


def test_embedding_failure_during_indexing_is_a01(client, auth, monkeypatch):
    def boom(*args, **kwargs):
        raise EmbeddingError("openai embeddings failed: secret-body", cause="03")

    monkeypatch.setattr(documents_api, "index_document", boom)
    response = upload(client, auth)
    body = assert_coded(response, "A0103-502", origin="AI provider")
    assert "Indexing failed" in body["detail"] and "secret-body" not in response.text


# --------------------------------------------------------------------------- ChromaDB and disk
def _real_chroma_errors():
    """Raise the exceptions chromadb itself raises for a dimension mismatch and a bad filter."""
    collection = chromadb.EphemeralClient().get_or_create_collection("error-codes-probe",
                                                                     embedding_function=None)
    collection.add(ids=["a"], embeddings=[[0.1, 0.2, 0.3]], documents=["x"])
    caught = {}
    for name, call in (("dimension", lambda: collection.query(query_embeddings=[[0.1] * 4], n_results=1)),
                       ("filter", lambda: collection.get(where={"$or": [{"a": 1}]}))):
        try:
            call()
        except Exception as exc:          # noqa: BLE001 - collecting chromadb's own exceptions
            caught[name] = exc
    return caught


def test_real_chromadb_errors_are_classified():
    caught = _real_chroma_errors()
    assert code_for_exception(caught["dimension"], "B0299") == "B0505"
    assert code_for_exception(caught["filter"], "B0299") == "B0506"     # a ValueError raised in chromadb


@pytest.mark.parametrize("exc, code", [
    (chroma_errors.InternalError("Nothing found on disk"), "B0508"),
    (chroma_errors.DuplicateIDError("dup"), "B0507"),
    (chroma_errors.VersionMismatchError(), "B0501"),
    (chroma_errors.ChromaError("other"), "B0503"),                     # the caller's store default
    (OSError(errno.ENOSPC, "No space left on device"), "B0702"),
    (PermissionError(errno.EACCES, "Permission denied"), "B0701"),
    (ValueError("not from chromadb"), "B0499"),                         # stays the caller's default
])
def test_exception_classification(exc, code):
    assert code_for_exception(exc, "B0499", store_default="B0503") == code


def test_chat_dimension_mismatch_is_b0505(client, auth, stub_generation, monkeypatch):
    dimension = _real_chroma_errors()["dimension"]

    def mismatched(*args, **kwargs):
        raise dimension

    monkeypatch.setattr(vs, "hybrid_search", mismatched)
    response = client.post(CHAT, headers=auth, json=chat_body("What is photosynthesis?"))
    body = assert_coded(response, "B0505-409")
    assert body["detail"].startswith("RAG request failed") and "dimension of" not in response.text


def test_chat_value_error_no_longer_leaks_as_422(client, auth, stub_generation, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("internal detail that must stay in the log")

    monkeypatch.setattr(vs, "hybrid_search", broken)
    response = client.post(CHAT, headers=auth, json=chat_body("What is photosynthesis?"))
    assert_coded(response, "B0299-500")
    assert "internal detail" not in response.text


# --------------------------------------------------------------------------- single suggestion
def test_bad_existing_suggestions_is_422_without_parser_text(client, auth):
    response = client.post("/api/v1/documents/doc-1/suggestions/1", headers=auth,
                           data={"existing_suggestions": "not json"},
                           files={"file": ("bio.txt", TEXT.encode(), "text/plain")})
    body = assert_coded(response, "B0904-422")
    assert body["detail"] == "existing_suggestions must be a JSON array of strings."


def test_suggestion_failure_does_not_echo_the_exception(client, auth, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("model said something secret")

    monkeypatch.setattr(documents_api, "generate_one_document_suggestion", broken)
    response = client.post("/api/v1/documents/doc-1/suggestions/1", headers=auth,
                           files={"file": ("bio.txt", TEXT.encode(), "text/plain")})
    body = assert_coded(response, "A0007-502", origin="AI provider")
    assert body["detail"] == "Suggestion generation failed. Please try again later."
    assert "secret" not in response.text


# --------------------------------------------------------------------------- fixes after the live fault tests
def test_failed_job_uses_the_codes_registered_status(client, auth, monkeypatch):
    """A disk-full failure in a background job is B0702-507 (it used to be reported as B0702-500)."""
    from support.jobs import JOBS, wait_done

    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(documents_api, "_run_index", disk_full)
    job_id = client.post(JOBS, headers=auth, data={"document_id": "doc-1", "course_id": "1", "owner_id": "10",
                                                   "visibility": "course"},
                         files={"file": ("bio.txt", TEXT.encode(), "text/plain")}).json()["job_id"]
    done = wait_done(client, auth, job_id)
    assert done["status"] == "failed" and done["code"] == "B0702-507" and done["error_code"] == 507


def test_error_after_the_vector_write_is_b0499_not_b9999(client, auth, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("blueprint store secret")

    monkeypatch.setattr(documents_api.blueprints, "delete_blueprint", broken)
    response = upload(client, auth)
    body = assert_coded(response, "B0499-502")
    assert "Indexing failed" in body["detail"] and "secret" not in response.text


def test_another_courses_upload_does_not_cancel_this_courses_job():
    import app.ingestion.index_jobs as index_jobs

    first, _ = index_jobs.create("shared-id", 1, "a.txt", "sha-a", background=False)
    second, _ = index_jobs.create("shared-id", 2, "a.txt", "sha-b", background=False)
    assert not index_jobs._cancel[first["job_id"]].is_set()
    third, _ = index_jobs.create("shared-id", 1, "a.txt", "sha-c", background=False)
    assert index_jobs._cancel[first["job_id"]].is_set()          # the same course still supersedes
    for record in (first, second, third):
        index_jobs.finish(record["job_id"])


def test_corrupt_runtime_config_is_not_overwritten(client, auth, runtime_path):
    from support.admin import post

    runtime_path.write_text("{not json", encoding="utf-8")
    body = assert_coded(post(client, auth), "B0103-500")
    assert "cannot be read" in body["detail"]
    assert runtime_path.read_text(encoding="utf-8") == "{not json"   # stored keys are not lost


def test_undecryptable_stored_key_blocks_a_save_that_keeps_it(client, auth, runtime_path):
    import json as _json
    from support.admin import post

    runtime_path.write_text(_json.dumps({"llm_provider": "openai", "llm_model": "m",
                                         "provider_api_keys": {"openai": "not-a-fernet-token"}}),
                            encoding="utf-8")
    assert_coded(post(client, auth), "B0102-503")
    # Re-entering the key replaces the unreadable one, so that save goes through.
    assert post(client, auth, openai_api_key="sk-test-openai-" + "a" * 30).status_code == 200


def test_ready_not_ready_has_a_code(monkeypatch):
    def broken():
        raise RuntimeError("chroma down")

    monkeypatch.setattr(vs, "get_collection", broken)
    response = TestClient(fastapi_app).get("/ready")
    body = response.json()
    assert response.status_code == 503 and body["status"] == "not_ready"
    assert body["code"] == "B0501-503" and body["display"] == "Backend returned error code B0501-503"
    assert body["detail"] == "backend not ready" and body["request_id"]


def test_illustration_failures_carry_a03_codes():
    from types import SimpleNamespace
    from app.tools import illustrations

    settings = SimpleNamespace(image_provider="openai", reuse_chat_api_key=False, llm_provider="openai",
                               image_openai_api_key="", image_gemini_api_key="")
    with pytest.raises(illustrations.IllustrationError) as missing_key:
        illustrations._selected_image_key(settings)
    assert missing_key.value.app_code == "A0310"
    with pytest.raises(RuntimeError) as empty:                     # still a RuntimeError for old callers
        illustrations._store_image(b"")
    assert empty.value.app_code == "A0306"
