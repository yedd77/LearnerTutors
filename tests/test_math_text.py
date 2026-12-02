"""Maths in generated content: inline LaTeX for /flashcards and /quiz, scripts in the PDFs."""
import json
from datetime import datetime

import pymupdf
import pytest
from pydantic import ValidationError

from app.pdf.components import has_scripts, rich_math
from app.pdf.exam_paper import render_exam_paper
from app.pdf.theme import FontSet
from app.services import flashcards as decks
from app.services import math_text
from app.services import practice_quiz as quizzes
from app.services.exam_paper import ExamPaper

FONTS = FontSet("Helvetica", "Helvetica-Bold")


# --------------------------------------------------------------------------- LaTeX helpers
def test_properly_escaped_json_keeps_latex_intact():
    raw = json.dumps({"front": r"What is \(\frac{d}{dx}x^n\)?", "back": r"\(nx^{n-1}\)"})
    card = decks.Flashcard.model_validate(json.loads(raw))
    assert card.front == r"What is \(\frac{d}{dx}x^n\)?" and card.back == r"\(nx^{n-1}\)"


def test_backslashes_lost_in_json_decoding_are_repaired():
    # The model wrote "\frac", "\times", "\beta" and "\neq" with single backslashes:
    # json.loads turns them into a form feed, tab, backspace and newline.
    decoded = json.loads(r'{"t": "\\(\frac{a}{b} \times \beta \neq 0\\)"}')["t"]
    assert "\f" in decoded and "\t" in decoded
    assert math_text.repair_escapes(decoded) == r"\(\frac{a}{b} \times \beta \neq 0\)"


def test_newlines_outside_formulas_are_left_alone():
    assert math_text.repair_escapes("Line one\nnext line") == "Line one\nnext line"


@pytest.mark.parametrize("value, ok", [
    (r"\(x^2\) and \(y\)", True),
    (r"plain text, costs $5", True),
    (r"\[ \int x\,dx \]", True),
    (r"\(x^2", False),
    (r"x^2\)", False),
    (r"\(a \(b\) c\)", False),
    (r"\(a\]", False),
])
def test_delimiters_must_pair_up(value, ok):
    assert math_text.math_is_balanced(value) is ok


def test_comparison_key_ignores_latex_spacing():
    assert math_text.comparison_key(r"\(\int 2x\,dx\)") == math_text.comparison_key(r"\(\int 2x dx\)")
    assert math_text.comparison_key(r"\(x^2\)") != math_text.comparison_key(r"\(x^3\)")


# --------------------------------------------------------------------------- flashcards / quiz
def test_flashcard_with_half_a_formula_is_rejected():
    with pytest.raises(ValidationError, match="closed"):
        decks.Flashcard(front=r"What is \(x^2?", back="The square of x.")


def test_quiz_options_differing_only_in_latex_spacing_are_rejected():
    with pytest.raises(ValidationError, match="different"):
        quizzes.QuizQuestion(question="Integrate 2x.", answer_index=0, explanation="Power rule.",
                             options=[r"\(x^2 + C\)", r"\(x^2+C\)", r"\(2x^2\)", r"\(x\)"])


def test_quiz_question_with_valid_latex_is_kept():
    q = quizzes.QuizQuestion(question=r"What is \(\frac{d}{dx}x^3\)?", answer_index=1,
                             explanation=r"Power rule: \(nx^{n-1}\).",
                             options=[r"\(x^2\)", r"\(3x^2\)", r"\(3x\)", r"\(x^3\)"])
    assert q.options[1] == r"\(3x^2\)"


def test_quiz_option_with_unpaired_delimiter_is_rejected():
    with pytest.raises(ValidationError, match="closed"):
        quizzes.QuizQuestion(question="Pick one.", answer_index=0, explanation="Because.",
                             options=[r"\(x^2", "b", "c", "d"])


# --------------------------------------------------------------------------- PDF scripts
@pytest.mark.parametrize("value, expected", [
    ("a^2 + b^2 = c^2", "a<super>2</super> + b<super>2</super> = c<super>2</super>"),
    ("x^-1", "x<super>-1</super>"),
    ("e^3x", "e<super>3x</super>"),
    ("x^(n-1)", "x<super>n-1</super>"),
    ("x^{n-1}", "x<super>n-1</super>"),
    ("e^(x^2)", "e<super>x<super>2</super></super>"),
    ("x_i", "x<sub>i</sub>"),
    ("x_(i+1)", "x<sub>i+1</sub>"),
    ("CO_2", "CO<sub>2</sub>"),
])
def test_plain_text_maths_becomes_scripts(value, expected):
    assert rich_math(value, FONTS) == expected


@pytest.mark.parametrize("value", ["file_name.pdf", "week_03.pdf", "snake_case_word", "2 ^ 3",
                                   "x^", "x^()"])
def test_words_and_lone_marks_stay_as_typed(value):
    assert rich_math(value, FONTS) == value


def test_model_output_cannot_inject_markup():
    out = rich_math("x^2 <super>bad</super> & <b>", FONTS)
    assert out == "x<super>2</super> &lt;super&gt;bad&lt;/super&gt; &amp; &lt;b&gt;"
    assert has_scripts(out) and not has_scripts(rich_math("plain", FONTS))


def test_exam_pdf_prints_scripts_not_carets():
    paper = ExamPaper.model_validate({"title": "Practice Exam: Calculus", "sections": [{
        "title": "Section A", "question_type": "short_answer", "questions": [
            {"text": "Differentiate x^(n-1) and e^(x^2) with respect to x.", "marks": 4},
            {"text": "Find the sum of x_i for i = 1 to n.", "marks": 2,
             "subparts": [{"text": "Write x_(i+1) in terms of x_i.", "marks": 2}]}]}]})
    result = render_exam_paper(paper, [], datetime(2026, 11, 30))
    text = " ".join(page.get_text() for page in pymupdf.open(stream=result.pdf, filetype="pdf"))
    assert "^" not in text and "x_i" not in text and "x_(" not in text
    assert "Differentiate x" in text and "n-1" in text
