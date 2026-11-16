# Tech Stack

Inferred from `requirements.txt`, `.env.example` and the source code (brownfield, no changes proposed).

## Runtime
| Layer | Technology |
|-------|------------|
| Language | Python 3.12 (`.venv` at the repo root) |
| Web framework | FastAPI (`>=0.115,<1.0`) on uvicorn[standard] |
| Config | pydantic-settings v2 + python-dotenv (`.env`), merged with `storage/runtime_config.json` |
| Validation | Pydantic v2 models (`app/schemas.py`, inline request models) |
| Vector DB | ChromaDB `PersistentClient` (`>=0.6,<2.0`), cosine HNSW, at `CHROMA_PATH` (default `./storage/chroma`) |
| HTTP clients | `requests` (sync provider calls), `httpx` (async chat generation) |
| LLM SDK | `google-genai` (Gemini chat, embeddings, images). OpenAI and Ollama are called over raw REST. |
| Secrets | `cryptography` Fernet (`RUNTIME_CONFIG_ENCRYPTION_KEY`), HMAC-SHA256 signed illustration URLs |
| Document parsing | PyMuPDF (PDF), python-docx, python-pptx, plain UTF-8 for TXT/MD |
| Uploads | python-multipart |

## AI Providers
| Purpose | Providers | Selected by |
|---------|-----------|-------------|
| Chat / generation | OpenAI, Gemini, Ollama | Moodle → `POST /api/v1/admin/config` (runtime) |
| Embeddings | OpenAI (`text-embedding-3-small`), Gemini (`gemini-embedding-001`, 768-d), Ollama (`nomic-embed-text`) | `.env`: `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` |
| Images (`/explain`) | OpenAI (e.g. `gpt-image-1`), Gemini | Moodle runtime config |

## Evaluation (offline)
- `ragas`, `langchain`, `langchain-community` (<0.4.2), `langchain-google-genai`, `langchain-ollama`, `pandas`, `rapidfuzz`.
- `eval/run_evaluation.py` imports `openai` directly, but that package is not declared in `requirements.txt`.

## Tooling
- **Tests:** none.
- **Lint/format/type-check:** none configured.
- **CI:** none.
- **Packaging:** `requirements.txt` only (no `pyproject.toml`). `ragas`, `langchain` and others are unpinned.

## Run
`uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`
