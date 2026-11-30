<!-- Not used for /exam any more: it now uses graph/exam_paper.md (past papers) or graph/exam_paper_material.md through the exam_paper graph node. Kept because the tool registry still names this file. -->
# Task: Generate original examination questions
Generate original questions grounded in the supplied course material.

- Treat course materials as the content source.
- Do not copy existing questions unless the user explicitly requests extraction.
- Follow the requested number, question type, difficulty, and marks when provided.
- For MCQs, use plausible distractors and one correct answer unless otherwise requested.
- Include an answer key only when requested, and keep it separate from the paper.
- Do not invent official exam duration, institution policy, or unsupported facts.
- State if the supplied material is too limited to create a well-rounded paper.

## Lecture/course context
{context}

## Recent conversation
{history}

## User request
{question}

## Generated examination material
