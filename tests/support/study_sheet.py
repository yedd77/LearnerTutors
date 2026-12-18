"""Course material, a fake study-sheet LLM (the ``sheet_llm`` fixture) and chat helpers."""
import pytest

import app.providers.llm_provider as llm_provider
from app.common import temp_files
from app.tools import notes_material
from app.tools import study_sheet as sheets
from helpers import chat_body, index_text


CHAT = "/api/v1/chat"


TOPIC = "photosynthesis light energy chloroplast glucose"


def material(n: int, course_id: int = 1, words: int = 60) -> None:
    """Index ``n`` on-topic chunks of about ``words`` words each."""
    for i in range(n):
        body = " ".join([f"Photosynthesis fact {i}:"] + ["light energy chloroplast glucose"] * (words // 4))
        index_text(f"c{course_id}doc{i}", body, course_id=course_id, filename=f"Biology_{i}.pdf" if course_id == 1 else f"Course{course_id}_{i}.pdf", page=i + 1)


def sample_sheet(**overrides) -> sheets.StudySheet:
    data = dict(
        title="Photosynthesis", coverage="sufficient",
        overview="Plants convert light energy into chemical energy stored in glucose.",
        key_concepts=[{"name": "Chloroplasts", "explanation": "Where photosynthesis happens"},
                      {"name": "Two stages", "explanation": "Light reactions and the Calvin cycle"}],
        definitions=[{"term": "Chlorophyll", "meaning": "Green pigment that absorbs light"}],
        processes=[{"name": "Light reactions", "steps": ["Water is split, releasing O₂",
                                                          "CO₂ is fixed in the stroma"]}],
        examples=["Greenhouses add CO₂ to raise yield"],
        formulas=[{"expression": "6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂",
                   "meaning": "Overall equation"}],
        important_details=["Oxygen comes from water"],
        summary=["Light energy becomes chemical energy"],
    )
    data.update(overrides)
    return sheets.StudySheet(**data)


@pytest.fixture
def sheet_llm(monkeypatch):
    """Stub the structured LLM calls of /notes; records each call.

    ``calls`` are the sheet-writing calls (StudySheet); ``plan_calls`` the
    document-selection calls, answered with ``plan`` (default: nothing picked,
    so the sheet comes from the vector hits alone).
    """

    class Stub:
        calls: list = []
        plan_calls: list = []
        sheet = sample_sheet()
        plan = notes_material.NotesPlan(scope="focused", documents=[])
        error: Exception | None = None
        plan_error: Exception | None = None

    stub = Stub()
    stub.calls = []
    stub.plan_calls = []

    async def fake_structured(messages, schema, provider=None, model=None, *, timeout=None,
                              fallback=None):
        if schema is notes_material.NotesPlan:
            stub.plan_calls.append({"messages": messages, "provider": provider, "model": model})
            if stub.plan_error is not None:
                raise stub.plan_error
            return stub.plan
        assert schema is sheets.StudySheet, f"unexpected structured call: {schema.__name__}"
        stub.calls.append({"messages": messages, "provider": provider, "model": model})
        if stub.error is not None:
            raise stub.error
        return stub.sheet

    monkeypatch.setattr(llm_provider, "generate_structured", fake_structured)
    return stub


def chat(client, auth, question=f"/notes {TOPIC}", **extra):
    response = client.post(CHAT, headers=auth, json=chat_body(question, **extra))
    assert response.status_code == 200, response.text
    return response.json()


def stored_files() -> list[str]:
    if not temp_files.GENERATED_DIR.is_dir():
        return []
    return sorted(p.name for p in temp_files.GENERATED_DIR.iterdir())
