"""The vision model's own API key and the "Enable image understanding" switch.

Moodle resolves which key to send (its own vision key, or a reused earlier key) in
``<provider>_vision_api_key``; the backend only stores it like the image and embedding
keys and uses it for every vision request. Without one, vision uses the chat key.
"""
import logging

from langchain_core.messages import AIMessage
import pytest

import app.config as config_module
import app.services.llm_provider as llm
from conftest import reset_settings_cache
from test_admin_config import decrypt, post, stored
from test_document_images import png, upload
from test_image_descriptions import UNDERSTANDING, image_records, ordered_page_pdf

CHAT_KEY = "sk-chat-openai-" + "a" * 30
VISION_KEY = "sk-vision-openai-" + "v" * 30
OTHER_VISION_KEY = "sk-vision-second-" + "w" * 30
GEMINI_VISION_KEY = "gemini-vision-key-" + "g" * 30
VISION = {"vision_provider": "openai", "vision_model": "vision-x"}


@pytest.fixture
def keys_used(monkeypatch):
    """Record the OpenAI/Gemini key each vision request was built with (never sent anywhere)."""
    used: list[str] = []

    class Chat:
        def invoke(self, messages):
            import json
            return AIMessage(content=json.dumps(UNDERSTANDING))

    def fake_chat_model(provider, model, *, json_mode=False, settings=None):
        settings = settings or config_module.get_settings()
        if provider in ("openai", "gemini"):                         # Ollama needs no key
            used.append(settings.openai_api_key if provider == "openai" else settings.gemini_api_key)
        return Chat()

    monkeypatch.setattr(llm, "_chat_model", fake_chat_model)
    return used


def settings():
    reset_settings_cache()
    return config_module.get_settings()


def describe():
    current = settings()
    return llm.describe_image(png(), "Describe.", current.vision_provider, current.vision_model)


# --------------------------------------------------------------------------- storage
def test_vision_keys_are_encrypted_in_their_own_section(client, auth, runtime_path):
    response = post(client, auth, **VISION, openai_vision_api_key=VISION_KEY,
                    gemini_vision_api_key=GEMINI_VISION_KEY)
    assert response.status_code == 200
    assert VISION_KEY not in runtime_path.read_text(encoding="utf-8")
    section = stored(runtime_path)["vision_provider_api_keys"]
    assert decrypt(section["openai"]) == VISION_KEY and decrypt(section["gemini"]) == GEMINI_VISION_KEY
    body = response.json()
    assert body["openai_vision_api_key_configured"] is True
    assert body["gemini_vision_api_key_configured"] is True
    assert VISION_KEY not in response.text and GEMINI_VISION_KEY not in response.text
    status = client.get("/api/v1/admin/config", headers=auth).json()
    assert status["openai_vision_api_key_configured"] is True
    assert "vision_reuse_api_key" not in stored(runtime_path) and "vision_enabled" not in stored(runtime_path)


def test_blank_vision_key_keeps_and_clear_flag_removes_it(client, auth, runtime_path):
    post(client, auth, **VISION, openai_vision_api_key=VISION_KEY)
    post(client, auth, **VISION, openai_vision_api_key="   ")
    assert decrypt(stored(runtime_path)["vision_provider_api_keys"]["openai"]) == VISION_KEY
    post(client, auth, **VISION)                                        # omitted: kept too
    assert settings().vision_openai_api_key == VISION_KEY
    body = post(client, auth, **VISION, clear_openai_vision_api_key=True).json()
    assert "openai" not in stored(runtime_path)["vision_provider_api_keys"]
    assert body["openai_vision_api_key_configured"] is False


def test_switching_provider_clears_the_old_providers_vision_key(client, auth, runtime_path):
    post(client, auth, **VISION, openai_vision_api_key=VISION_KEY)
    post(client, auth, vision_provider="gemini", vision_model="gem-vision",
         gemini_vision_api_key=GEMINI_VISION_KEY, clear_openai_vision_api_key=True)
    assert set(stored(runtime_path)["vision_provider_api_keys"]) == {"gemini"}


@pytest.mark.parametrize("bad_key", ["short", "x" * 513])
def test_vision_key_length_is_validated_without_echo(client, auth, bad_key):
    response = post(client, auth, **VISION, openai_vision_api_key=bad_key)
    assert response.status_code == 422 and bad_key not in response.text


# --------------------------------------------------------------------------- switch
def test_vision_disabled_stores_off_even_with_a_provider_and_model(client, auth, runtime_path):
    body = post(client, auth, **VISION, vision_enabled=False).json()
    assert (body["vision_provider"], body["vision_model"]) == ("", "")
    assert (stored(runtime_path)["vision_provider"], stored(runtime_path)["vision_model"]) == ("", "")
    assert body["vision_changed"] is False                               # it was already off


def test_vision_disabled_skips_the_vision_check(client, auth):
    response = client.post("/api/v1/admin/test-configuration", headers=auth, json={
        "llm_provider": "ollama", "llm_model": "qwen", **VISION, "vision_enabled": False,
        "openai_vision_api_key": VISION_KEY})
    assert response.json()["results"]["vision"] == {"status": "skipped",
                                                     "message": "No vision model is configured."}


def test_old_clients_without_the_switch_keep_working(client, auth, runtime_path):
    assert post(client, auth, **VISION).json()["vision_provider"] == "openai"     # default enabled
    assert post(client, auth, vision_provider="", vision_model="").json()["vision_provider"] == ""


def test_reuse_flag_is_informational_only(client, auth, keys_used, runtime_path):
    post(client, auth, **VISION, openai_api_key=CHAT_KEY, openai_vision_api_key=VISION_KEY,
         vision_reuse_api_key=True)
    describe()
    assert keys_used == [VISION_KEY]                                     # the key that was sent
    assert "vision_reuse_api_key" not in stored(runtime_path)


# --------------------------------------------------------------------------- which key is used
def test_old_moodle_without_a_vision_key_uses_the_chat_key(client, auth, keys_used):
    post(client, auth, **VISION, openai_api_key=CHAT_KEY)
    describe()
    assert keys_used == [CHAT_KEY]


def test_old_install_falls_back_to_the_env_chat_key(client, auth, configure, keys_used):
    configure(OPENAI_API_KEY="sk-env-chat-" + "e" * 30)
    post(client, auth, **VISION)
    describe()
    assert keys_used == ["sk-env-chat-" + "e" * 30]


def test_a_vision_key_is_used_even_when_chat_runs_on_another_provider(client, auth, keys_used, configure):
    configure(MOODLE_RUNTIME_LLM_PROVIDER="ollama")
    post(client, auth, llm_provider="ollama", llm_model="qwen", **VISION, openai_vision_api_key=VISION_KEY)
    assert settings().openai_api_key == ""                               # no OpenAI chat key at all
    describe()
    assert keys_used == [VISION_KEY]


def test_indexing_uses_the_vision_key_and_never_the_chat_key(client, auth, keys_used):
    post(client, auth, **VISION, openai_api_key=CHAT_KEY, openai_vision_api_key=VISION_KEY)
    upload(client, auth, "p.pdf", ordered_page_pdf())
    assert keys_used and set(keys_used) == {VISION_KEY}
    assert len(image_records()) == 1


def test_chat_requests_keep_using_the_chat_key(client, auth, keys_used):
    post(client, auth, **VISION, openai_api_key=CHAT_KEY, openai_vision_api_key=VISION_KEY)
    reset_settings_cache()
    llm.generate_messages([{"role": "user", "content": "hi"}], "openai", "chat-model-x")
    assert keys_used == [CHAT_KEY]


def test_clearing_the_vision_key_falls_back_to_the_chat_key(client, auth, keys_used):
    post(client, auth, **VISION, openai_api_key=CHAT_KEY, openai_vision_api_key=VISION_KEY)
    post(client, auth, **VISION, clear_openai_vision_api_key=True)
    describe()
    assert keys_used == [CHAT_KEY]


def test_gemini_vision_key_is_used_for_gemini(client, auth, keys_used):
    post(client, auth, vision_provider="gemini", vision_model="gem-vision",
         gemini_api_key="gemini-chat-key-" + "c" * 30, gemini_vision_api_key=GEMINI_VISION_KEY)
    describe()
    assert keys_used == [GEMINI_VISION_KEY]


def test_missing_vision_key_message_names_the_vision_model(client, auth):
    post(client, auth, llm_provider="ollama", llm_model="qwen", **VISION)
    with pytest.raises(llm.ProviderError, match="No OpenAI API key is configured for the vision model"):
        describe()


# --------------------------------------------------------------------------- change reporting
def test_a_vision_key_change_is_not_a_vision_change(client, auth):
    post(client, auth, **VISION, openai_vision_api_key=VISION_KEY)
    body = post(client, auth, **VISION, openai_vision_api_key=OTHER_VISION_KEY).json()
    assert body["vision_changed"] is False and body["reindex_required"] is False
    assert settings().vision_openai_api_key == OTHER_VISION_KEY
    body = post(client, auth, **VISION, clear_openai_vision_api_key=True).json()
    assert body["vision_changed"] is False and body["reindex_required"] is False


# --------------------------------------------------------------------------- configuration test
def test_configuration_test_uses_the_typed_vision_key(client, auth, keys_used):
    response = client.post("/api/v1/admin/test-configuration", headers=auth, json={
        "llm_provider": "ollama", "llm_model": "qwen", **VISION, "openai_vision_api_key": VISION_KEY})
    assert response.json()["results"]["vision"]["status"] == "pass"
    assert keys_used == [VISION_KEY]
    assert settings().vision_openai_api_key == ""                        # nothing was saved
    assert VISION_KEY not in response.text


def test_configuration_test_without_any_key_names_the_vision_model(client, auth):
    response = client.post("/api/v1/admin/test-configuration", headers=auth, json={
        "llm_provider": "ollama", "llm_model": "qwen", **VISION})
    assert response.json()["results"]["vision"] == {
        "status": "fail", "message": "No OpenAI API key is configured for the vision model."}


def test_key_values_never_reach_responses_or_logs(client, auth, keys_used, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)

    class Failing:
        def invoke(self, messages):
            raise RuntimeError(f"provider rejected key {VISION_KEY}")     # worst case: SDK echoes it

    post(client, auth, **VISION, openai_vision_api_key=VISION_KEY)
    monkeypatch.setattr(llm, "_chat_model", lambda *a, **k: Failing())
    response = client.post("/api/v1/admin/test-configuration", headers=auth, json={
        "llm_provider": "ollama", "llm_model": "qwen", **VISION, "openai_vision_api_key": VISION_KEY})
    body = client.get("/api/v1/admin/config", headers=auth).text
    assert response.json()["results"]["vision"]["status"] == "fail"
    assert VISION_KEY not in response.text and VISION_KEY not in body
    assert VISION_KEY not in caplog.text
