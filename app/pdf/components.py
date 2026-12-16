"""Reusable PDF building blocks: text styles, section blocks, header and footer."""
from dataclasses import dataclass
from xml.sax.saxutils import escape

from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Paragraph, Table, TableStyle

from app.pdf.theme import FontSet, SectionStyle, Theme


def text(value: str) -> str:
    """Escape plain text for a ReportLab Paragraph (its markup is XML-like)."""
    return escape(str(value))


_SUBSCRIPTS = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎",
                       "0123456789+-=()"))
_SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ",
                         "0123456789+-=()n"))


def rich(value: str, fonts: FontSet) -> str:
    """Escape ``value`` and make every character printable with ``fonts``.

    Unicode sub/superscript characters the main font lacks become <sub>/<super>
    markup (any font can draw them); other missing characters are drawn with
    the symbol font when it has them.
    """
    out = []
    for ch in str(value):
        code = ord(ch)
        has = fonts.covered is None or code in fonts.covered or ch.isspace()
        if ch in _SUBSCRIPTS and not has:
            out.append(f"<sub>{escape(_SUBSCRIPTS[ch])}</sub>")
        elif ch in _SUPERSCRIPTS and not has:
            out.append(f"<super>{escape(_SUPERSCRIPTS[ch])}</super>")
        elif not has and fonts.symbol and code in fonts.symbol_covered:
            out.append(f'<font name="{fonts.symbol}">{escape(ch)}</font>')
        else:
            out.append(escape(ch))
    return "".join(out).replace("</sub><sub>", "").replace("</super><super>", "")


# Plain-text maths in model output (study sheets, exam papers): ``x^2``,
# ``x^(n-1)``, ``x^{n-1}``, ``e^(x^2)``, ``x_i``, ``x_(i+1)``. Same superscript rule
# as the Moodle plugin: after ``^`` an optional minus sign, then letters and digits.
_BRACKETS = {"(": ")", "{": "}"}
_MINUS = ("-", "−")
# A subscript needs a short base (``x_i``, ``CO_2``) and a short part, so
# snake_case words and file names (``file_name``, ``week_03.pdf``) stay as typed.
_SUB_BASE_MAX = 3
_SUB_PART_MAX = 2


def _group_end(value: str, start: int) -> int | None:
    """Index of the bracket closing the one at ``start``, or None if it never closes."""
    opener, closer, depth = value[start], _BRACKETS[value[start]], 0
    for i in range(start, len(value)):
        if value[i] == opener:
            depth += 1
        elif value[i] == closer:
            depth -= 1
            if depth == 0:
                return i
    return None


def _run(value: str, start: int) -> int:
    """End of the run of letters and digits starting at ``start``."""
    end = start
    while end < len(value) and value[end].isalnum():
        end += 1
    return end


def _base_length(value: str, end: int) -> int:
    """Length of the run of letters and digits ending just before ``end``."""
    start = end
    while start > 0 and value[start - 1].isalnum():
        start -= 1
    return end - start


def _script(value: str, i: int) -> tuple[str, str, int] | None:
    """The super/subscript starting at ``value[i]`` ('^' or '_'), or None to keep it literal.

    Returns (tag, inner text, index after the script).
    """
    mark, prev = value[i], value[i - 1] if i else ""
    nxt = i + 1
    if mark == "^":
        if not prev or prev.isspace():
            return None
        if nxt < len(value) and value[nxt] in _BRACKETS:
            end = _group_end(value, nxt)
            return ("super", value[nxt + 1:end], end + 1) if end and end > nxt + 1 else None
        sign = 1 if nxt < len(value) and value[nxt] in _MINUS else 0
        end = _run(value, nxt + sign)
        return ("super", value[nxt:end], end) if end > nxt + sign else None
    # "_": only after a short base of letters/digits (or a closing bracket).
    if not prev or not (prev.isalnum() or prev in ")}"):
        return None
    if prev.isalnum() and _base_length(value, i) > _SUB_BASE_MAX:
        return None
    if nxt < len(value) and value[nxt] in _BRACKETS:
        end = _group_end(value, nxt)
        return ("sub", value[nxt + 1:end], end + 1) if end and end > nxt + 1 else None
    end = _run(value, nxt)
    if not 1 <= end - nxt <= _SUB_PART_MAX or (end < len(value) and value[end] == "_"):
        return None
    return ("sub", value[nxt:end], end)


def rich_math(value: str, fonts: FontSet) -> str:
    """``rich`` plus caret/underscore maths as real super- and subscripts.

    The text is split into plain runs and scripts first; every plain run goes
    through ``rich`` (escaped), and only this function adds ``<super>``/``<sub>``,
    so model output can never inject ReportLab markup. Scripts may nest
    (``e^(x^2)``).
    """
    value = str(value)
    out, plain, i = [], [], 0
    while i < len(value):
        script = _script(value, i) if value[i] in "^_" else None
        if script is None:
            plain.append(value[i])
            i += 1
            continue
        tag, inner, i = script
        out.append(rich("".join(plain), fonts))
        plain = []
        out.append(f"<{tag}>{rich_math(inner, fonts)}</{tag}>")
    out.append(rich("".join(plain), fonts))
    return "".join(out)


def has_scripts(markup: str) -> bool:
    """True when Paragraph markup contains super- or subscripts (they need extra leading)."""
    return "<super>" in markup or "<sub>" in markup


@dataclass(frozen=True)
class Styles:
    """Paragraph styles for one theme at one scale."""
    title: ParagraphStyle
    subtitle: ParagraphStyle
    heading: ParagraphStyle
    lead: ParagraphStyle
    body: ParagraphStyle
    bullet: ParagraphStyle
    footer: ParagraphStyle
    scale: float
    fonts: FontSet


def make_styles(theme: Theme, scale: float = 1.0) -> Styles:
    """Build the styles; body text is never smaller than ``theme.min_body_size``."""
    fonts = theme.fonts()
    regular, bold = fonts.regular, fonts.bold
    body_size = max(theme.min_body_size, theme.body_size * scale)
    lead = body_size * 1.28
    body = ParagraphStyle("body", fontName=regular, fontSize=body_size, leading=lead,
                          textColor=theme.color(theme.text))
    return Styles(
        title=ParagraphStyle("title", fontName=bold, fontSize=theme.title_size * scale,
                             leading=theme.title_size * scale * 1.15,
                             textColor=theme.color(theme.text)),
        subtitle=ParagraphStyle("subtitle", fontName=regular, fontSize=max(theme.min_body_size, 8.5 * scale),
                                leading=max(theme.min_body_size, 8.5 * scale) * 1.3,
                                textColor=theme.color(theme.muted)),
        heading=ParagraphStyle("heading", fontName=bold,
                               fontSize=max(theme.min_body_size + 0.5, theme.heading_size * scale),
                               leading=max(theme.min_body_size + 0.5, theme.heading_size * scale) * 1.2),
        lead=ParagraphStyle("lead", parent=body,
                            fontSize=max(body_size, theme.lead_size * scale),
                            leading=max(body_size, theme.lead_size * scale) * 1.38),
        body=body,
        bullet=ParagraphStyle("bullet", parent=body, leftIndent=body_size * 1.05,
                              bulletIndent=0, bulletFontName=bold),
        footer=ParagraphStyle("footer", fontName=regular, fontSize=theme.footer_size,
                              leading=theme.footer_size * 1.35,
                              textColor=theme.color(theme.muted)),
        scale=scale,
        fonts=fonts,
    )


def section_card(section: SectionStyle, rows: list, width: float, theme: Theme,
                 styles: Styles) -> Table:
    """A section: coloured heading on a ruled line, then one table row per item.

    Open sections have no box, so whitespace and the heading rule separate them
    (the ruled heading is the sheet's repeated motif, like a notebook margin).
    Callout sections (important details, summary) sit in a tinted box because they hold
    the points a student should re-read last.

    Rows are separate table rows so a section can split across pages when a
    document needs more than one page.
    """
    s = styles.scale
    accent = theme.color(section.accent)
    heading_style = ParagraphStyle("card-heading", parent=styles.heading, textColor=accent)
    heading = Paragraph(text(section.label), heading_style)
    pad = 6.0 * s + 1 if section.callout else 0
    data = [[heading]] + [[row] for row in rows]
    style = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.9 if not section.callout else 0.6, accent),
        ("LEFTPADDING", (0, 0), (-1, -1), pad), ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6 * s), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6 * s),
        ("TOPPADDING", (0, 0), (-1, 0), pad * 0.8), ("BOTTOMPADDING", (0, 0), (-1, 0), 3.0 * s),
        ("TOPPADDING", (0, 1), (-1, 1), 4.5 * s),
        ("BOTTOMPADDING", (0, -1), (-1, -1), pad * 0.8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    if section.callout and section.tint:
        style += [("BACKGROUND", (0, 0), (-1, -1), theme.color(section.tint)),
                  ("ROUNDEDCORNERS", [theme.corner_radius] * 4)]
    return Table(data, colWidths=[width], style=TableStyle(style), splitByRow=1, repeatRows=1)


def accent_bullet_style(section: SectionStyle, theme: Theme, styles: Styles) -> ParagraphStyle:
    """Bullet style whose bullet glyph uses the section accent colour."""
    return ParagraphStyle(f"bullet-{section.label}", parent=styles.bullet,
                          bulletColor=theme.color(section.accent))


def draw_header(canvas, theme: Theme, styles: Styles, title: str, subtitle: str,
                top: float, width: float, show_brand: bool = True) -> float:
    """Draw the header at ``top``: title, date line, brand, and a teal rule; return its height.

    No band or box: the title is the page's focal point and the heavy rule
    under it echoes the ruled section headings below. ``show_brand=False``
    leaves the brand to the footer, so the title stands alone.
    """
    x = theme.margin
    title_par = Paragraph(rich(title, styles.fonts), styles.title)
    sub_par = Paragraph(text(subtitle), styles.subtitle)
    brand_style = ParagraphStyle("brand", parent=styles.subtitle, fontName=styles.fonts.bold,
                                 textColor=theme.color(theme.primary), alignment=2)
    brand = Paragraph(text(theme.brand_name), brand_style)
    brand_w = (stringWidth(theme.brand_name, styles.fonts.bold, brand_style.fontSize) + 6
               if show_brand else 0)
    inner_w = width - brand_w - (8 if show_brand else 0)
    _, th = title_par.wrap(inner_w, 200)
    _, sh = sub_par.wrap(inner_w, 50)
    rule_gap, rule_w = 5.0 * styles.scale, 1.8
    height = th + 2 + sh + rule_gap + rule_w
    title_par.drawOn(canvas, x, top - th)
    sub_par.drawOn(canvas, x, top - th - 2 - sh)
    if show_brand:
        _, bh = brand.wrap(brand_w, 30)
        brand.drawOn(canvas, x + width - brand_w, top - th - 2 - sh + (sh - bh) / 2)
    canvas.saveState()
    canvas.setStrokeColor(theme.color(theme.primary))
    canvas.setLineWidth(rule_w)
    rule_y = top - height + rule_w / 2
    canvas.line(x, rule_y, x + width, rule_y)
    canvas.restoreState()
    return height


_PAGE_LABEL_W = 60  # room reserved on the right for "Page x of n"


def _brand_line(theme: Theme, styles: Styles) -> Paragraph:
    """Branding and the AI-generated notice."""
    return Paragraph(
        f"<b>{text(theme.brand_name)}</b> · AI-generated from your course materials. "
        "Check important details against the original documents.", styles.footer)


def footer_paragraph(sources_text: str, theme: Theme, styles: Styles) -> Paragraph:
    """The wrapped sources line shown in the footer."""
    return Paragraph(sources_text, styles.footer)


def draw_footer(canvas, theme: Theme, styles: Styles, sources: Paragraph | None, page: int,
                pages: int, width: float) -> None:
    """Draw sources (when given), page number and branding at the bottom margin."""
    x, bottom = theme.margin, theme.margin
    brand = _brand_line(theme, styles)
    _, bh = brand.wrap(width - _PAGE_LABEL_W, 40)
    brand.drawOn(canvas, x, bottom)
    sh = 0
    if sources is not None:
        _, sh = sources.wrap(width - _PAGE_LABEL_W, 200)
        sources.drawOn(canvas, x, bottom + bh + 1)
    canvas.saveState()
    canvas.setFont(styles.footer.fontName, theme.footer_size)
    canvas.setFillColor(theme.color(theme.muted))
    canvas.drawRightString(x + width, bottom, f"Page {page} of {pages}")
    canvas.setStrokeColor(theme.color(theme.rule))
    canvas.setLineWidth(0.6)
    rule_y = bottom + bh + sh + 4
    canvas.line(x, rule_y, x + width, rule_y)
    canvas.restoreState()


def footer_height(sources: Paragraph | None, theme: Theme, styles: Styles, width: float) -> float:
    """Height the footer needs, including its rule (no sources line when ``sources`` is None)."""
    _, bh = _brand_line(theme, styles).wrap(width - _PAGE_LABEL_W, 40)
    sh = sources.wrap(width - _PAGE_LABEL_W, 200)[1] if sources is not None else 0
    return bh + sh + 6
