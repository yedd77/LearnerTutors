# Product Guide — LearnerTutors (RAG Assistant Backend)

## Vision
A course-grounded AI study assistant for Moodle. Students get trustworthy answers, revision material and practice questions that are drawn **only** from the documents their course provides or that they upload themselves, with source citations back to the file and page.

## Product Shape
- **This repo:** a FastAPI backend ("RAG Assistant API") that parses, chunks, embeds and retrieves course documents, then generates grounded answers.
- **Companion (external):** a Moodle local plugin, "Course Learning Assistant" (PHP). It owns user identity, enrolment and permission checks, the chat UI, and the admin settings page. It talks to this backend over HTTP using a shared `RAG_API_KEY`.

## Target Users
| User | Need |
|------|------|
| Students | Ask questions about course material; generate notes, flashcards, quizzes and study guides; see where answers came from |
| Instructors / course staff | Upload course-wide documents and toggle whether each one is used for retrieval |
| Moodle site administrators | Pick chat and image providers and models and supply API keys without touching the server |
| Developers / researchers | Measure answer quality (RAGAS faithfulness, relevancy, context precision and recall) |

## Core Features (implemented)
1. **Grounded chat** (`POST /api/v1/chat`): course-scoped retrieval, `[Sn]` source markers, and conversation history (last 6 turns).
2. **Prompt tools**, chosen by slash command, natural-language rules or an explicit `tool_id`:
   - ask (default)
   - `/exam`
   - `/notes`
   - `/summarize`
   - `/flashcards`
   - `/explain` (also generates an AI illustration)
   - `/quiz`
   - `/studyguide`
   - `/extract` (verbatim text)
3. **Document indexing**: PDF, DOCX, PPTX, TXT and MD, page/slide-aware. Course-wide documents only. Personal student uploads were removed on 2026-11-16 (DECISION-003), and the API rejects them. Retrieval can be toggled per document, and documents can be re-indexed or deleted.
4. **Starter suggestions**: three LLM-generated starter questions per document, with single-slot regeneration.
5. **Runtime provider configuration**: Moodle pushes the chat and image provider, model and keys. Keys are Fernet-encrypted at rest and applied without a restart.
6. **Multi-provider support**: OpenAI, Gemini and Ollama for chat. Embeddings are configured independently. OpenAI and Gemini for images.
7. **Operations**:
   - `/health` and `/ready` endpoints
   - request-ID correlated timing logs
   - API docs disabled in production
8. **Evaluation pipeline**: synthetic test-set generation, a batch RAG runner and RAGAS scoring.

## Goals
- Answers stay grounded in retrieved material and cite their sources.
- A student never retrieves another course's material, and legacy personal uploads are never retrieved by anyone.
- Admins can change providers and models from Moodle with zero downtime.
- Measurable quality through a repeatable evaluation.

## Success Metrics
- RAGAS faithfulness and context precision tracked over time (`eval/results/`).
- No cross-course or cross-user retrieval leaks (verified by tests).
- Indexing success rate across supported file types.
- p95 chat latency, visible in the `chat.finish total_ms` logs.

## Constraints & Known Limitations
- No OCR, so scanned PDFs fail to index.
- Chunks are character windows, not semantic boundaries.
- No similarity threshold, so weakly related chunks can still be used as context.
- Indexing and suggestion generation are synchronous request handlers.
- The shared API key authenticates Moodle, not end users. Authorization stays in Moodle.
- Past papers are not separated from other course documents.
- Changing the embedding provider or model points to a new, empty collection, so documents must be re-indexed.
