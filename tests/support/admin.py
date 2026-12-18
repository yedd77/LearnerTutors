"""Helpers for the admin configuration endpoints."""
import json

from cryptography.fernet import Fernet


BASE = {"llm_provider": "openai", "llm_model": "chat-model-x"}


def post(client, auth, **fields):
    return client.post("/api/v1/admin/config", headers=auth, json={**BASE, **fields})


def stored(runtime_path):
    return json.loads(runtime_path.read_text(encoding="utf-8"))


def decrypt(token: str) -> str:
    return Fernet(__import__("os").environ["RUNTIME_CONFIG_ENCRYPTION_KEY"].encode()).decrypt(token.encode()).decode()
