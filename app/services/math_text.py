"""Inline LaTeX in /flashcards and /quiz text: repair, pairing check and comparison key.

Moodle typesets ``\\( ... \\)`` (and ``\\[ ... \\]``) with MathJax, so the model
writes maths that way. Three problems are handled here:

* A model that forgets to escape a backslash in its JSON turns ``\\frac`` into a
  form feed plus "rac" (likewise ``\\times``, ``\\beta``, ``\\neq``, ``\\rho``).
  ``repair_escapes`` turns those control characters back into the command.
* Unpaired delimiters would give MathJax half a formula: ``math_is_balanced``.
* Two strings that differ only in LaTeX spacing look identical to a student:
  ``comparison_key`` ignores that spacing.
"""
import re

# Control characters a JSON decoder makes from an unescaped backslash, and the
# letter they stood for. \t, \b and \f never belong in card text, so they are
# repaired wherever a letter follows; \n and \r only inside a formula.
_ALWAYS = {"\t": "t", "\b": "b", "\f": "f"}
_IN_MATH = {"\n": "n", "\r": "r"}
_OPEN = {"\\(": "\\)", "\\[": "\\]"}
_SPACING = re.compile(r"\\[,;:!]|\\q?quad\b|\s+")
_SEGMENT = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.DOTALL)


def repair_escapes(value: str) -> str:
    """Restore LaTeX commands that a JSON decoder turned into control characters."""
    if not isinstance(value, str) or not any(ch in value for ch in (*_ALWAYS, *_IN_MATH)):
        return value
    out: list[str] = []
    in_math = False
    for i, ch in enumerate(value):
        following = value[i + 1] if i + 1 < len(value) else ""
        pair = value[i:i + 2]
        if pair in _OPEN:
            in_math = True
        elif pair in _OPEN.values():
            in_math = False
        letter = _ALWAYS.get(ch) or (_IN_MATH.get(ch) if in_math else None)
        if letter and following.isascii() and following.isalpha():
            out.append("\\" + letter)
        else:
            out.append(ch)
    return "".join(out)


def math_is_balanced(value: str) -> bool:
    """True when every ``\\(`` / ``\\[`` is closed by its partner, with no nesting."""
    expected = None
    i = 0
    while i < len(value) - 1:
        pair = value[i:i + 2]
        if pair in _OPEN:
            if expected is not None:
                return False
            expected = _OPEN[pair]
            i += 2
            continue
        if pair in _OPEN.values():
            if pair != expected:
                return False
            expected = None
            i += 2
            continue
        i += 2 if value[i] == "\\" else 1     # skip the escaped character of other commands
    return expected is None


def comparison_key(value: str) -> str:
    """Case-insensitive key that ignores spacing inside formulas (``\\,``, ``\\quad``, spaces)."""
    def squeeze(match: re.Match) -> str:
        inner = match.group(1) if match.group(1) is not None else match.group(2)
        return "\\(" + _SPACING.sub("", inner) + "\\)"
    return " ".join(_SEGMENT.sub(squeeze, value).split()).casefold()


def check_text(value: str) -> str:
    """Validator helper: raise ValueError when a formula's delimiters do not pair up."""
    if not math_is_balanced(value):
        raise ValueError("Every \\( must be closed by \\) (and every \\[ by \\]).")
    return value
