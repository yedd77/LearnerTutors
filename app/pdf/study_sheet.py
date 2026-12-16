"""Render a ``StudySheet`` as an A4 revision sheet PDF.

Layout (one page): title with a teal rule, the overview as a lead paragraph and
the learning objectives full width, the other sections as open ruled blocks in
two balanced columns ("Important details" as the one coral callout),
comparisons and a tinted summary full width, and a footer with the page number
and branding (no sources line). Only sections with content appear. Processes print as
numbered steps, comparisons as a grid (stacked when the column is too narrow),
definitions with the term on its own line.
Document figures (``SheetImage``) sit inside their section, right after the
item they illustrate, with the document's own caption.

Design decisions (one reason each):
- Palette: one teal for structure, one coral accent only on "Important details"
  (the box a student re-reads last), slate neutrals; every text pair is WCAG AA.
- Type: a humanist sans with wide Unicode coverage (DejaVu, Arial, Segoe UI) so
  formulas and symbols print on Windows and Linux servers alike.
- Motif: ruled section headings, like a notebook margin, echoed by the title rule.
- Focal point: the title stands alone in the header; the brand and the AI notice
  sit in the footer.
- Learning objectives are tick boxes because the sheet is revised on paper.
- Tinted boxes only for the two recall sections; no shadows, glows or stripes.

Fitting: the page is tried at a few decreasing scales, but body text never
goes below ``Theme.min_body_size``. If it still does not fit, nothing is cut:
the sheet flows through two columns across as many pages as needed, at full
size, and the page count is returned so the caller can tell the student.
"""
import io
import logging
from dataclasses import dataclass
from datetime import datetime

from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, NextPageTemplate,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

from app.pdf import components as ui
from app.pdf.theme import DEFAULT_THEME, Theme
from app.schemas import SourceItem
from app.services.study_sheet import StudySheet

logger = logging.getLogger(__name__)

# Largest first: short sheets grow to fill the page, long ones shrink (to a floor).
SCALES = (1.2, 1.15, 1.1, 1.05, 1.0, 0.95, 0.9, 0.85, 0.8)
# Two-column sections, in reading order. Learning objectives sit full width under the
# overview and comparisons full width above the summary when the sheet fits one page
# (in the multi-page flow comparisons join the columns, stacked if the column is narrow).
COLUMN_SECTIONS = ("key_concepts", "definitions", "processes", "classifications", "examples",
                   "formulas", "important_details")
TOP_SECTIONS = ("overview", "learning_objectives")
WIDE_SECTIONS = ("comparisons",)
COMPARISON_MIN_COLUMN = 30 * mm      # narrower columns are stacked instead of a grid
CHECKBOX = "\u2610"                   # open tick box for learning objectives
MAX_SOURCE_FILES = 8


@dataclass(frozen=True)
class RenderResult:
    """The PDF and how many pages it has."""
    pdf: bytes
    pages: int
    scale: float


@dataclass(frozen=True)
class SheetImage:
    """A document figure to show in ``section`` after item ``after_item`` (1-based; None = end)."""
    section: str
    png: bytes
    caption: str = ""
    after_item: int | None = None


# --------------------------------------------------------------------------- content
def _figure(image: SheetImage, theme: Theme, styles: ui.Styles, width: float) -> list | None:
    """The figure scaled to the card width (and the theme's maximum height), plus its caption."""
    try:
        reader = ImageReader(io.BytesIO(image.png))
        native_w, native_h = reader.getSize()
    except Exception as exc:              # unreadable image: the sheet goes on without it
        logger.warning("pdf.study_sheet.figure_skipped error=%s", type(exc).__name__)
        return None
    if not native_w or not native_h:
        return None
    ratio = min(width / native_w, theme.figure_max_height / native_h, 1.6)
    flowables = [Image(io.BytesIO(image.png), width=native_w * ratio, height=native_h * ratio,
                       hAlign="CENTER")]
    if image.caption:
        caption = ParagraphStyle("figure-caption", parent=styles.footer, alignment=1,
                                 fontSize=max(theme.footer_size, styles.body.fontSize - 1.4),
                                 leading=max(theme.footer_size, styles.body.fontSize - 1.4) * 1.3)
        flowables += [Spacer(1, 1.2), Paragraph(ui.text(image.caption), caption)]
    return flowables


def _glyph_font(char: str, fonts) -> str | None:
    """A registered font that can draw ``char`` (main font first), or None."""
    code = ord(char)
    if fonts.covered is not None and code in fonts.covered:
        return fonts.regular
    if fonts.symbol and code in fonts.symbol_covered:
        return fonts.symbol
    return None


def _item_groups(key: str, sheet: StudySheet, theme: Theme, styles: ui.Styles,
                 width: float) -> list[list]:
    """The rows of each item of one section (one inner list per item, in order).

    Every row is small (one paragraph, one step, one compared aspect), so a
    long section can split across columns and pages between any two rows.
    """
    section = theme.sections[key]
    accent = section.accent
    muted = theme.muted
    bullet = ui.accent_bullet_style(section, theme, styles)
    size = styles.body.fontSize

    def t(value: str) -> str:
        # Plain-text maths (x^2, x_i) becomes real super- and subscripts.
        return ui.rich_math(value, styles.fonts)

    def bullets(items: list[str]) -> list[list]:
        return [[Paragraph(t(item), bullet, bulletText="•")] for item in items]

    if key == "learning_objectives":
        # Open tick boxes: a printed handout is revised with a pen, and the
        # student ticks each objective off once they can do it.
        box_font = _glyph_font(CHECKBOX, styles.fonts)
        if box_font is None:
            return bullets(sheet.learning_objectives)
        box = ParagraphStyle("objective", parent=bullet, bulletFontName=box_font,
                             bulletFontSize=size * 1.05, leftIndent=size * 1.45)
        return [[Paragraph(t(item), box, bulletText=CHECKBOX)] for item in sheet.learning_objectives]
    if key in ("examples", "important_details", "summary"):
        return bullets(getattr(sheet, key))
    if key == "key_concepts":
        # Name first in bold, then the explanation: a concept is explained, not just named.
        return [[Paragraph(f"<b>{t(c.name)}</b>" + (f": {t(c.explanation)}" if c.explanation else ""),
                           bullet, bulletText="•")] for c in sheet.key_concepts]
    if key == "definitions":
        # The term on its own line in the accent colour, the meaning indented below.
        term = ParagraphStyle("term", parent=styles.body, textColor=theme.color(accent),
                              fontName=styles.fonts.bold, spaceAfter=0.6)
        meaning = ParagraphStyle("meaning", parent=styles.body, leftIndent=size * 0.9)
        return [[[Paragraph(t(d.term), term), Paragraph(t(d.meaning), meaning)]]
                for d in sheet.definitions]
    if key == "formulas":
        # Extra leading so sub/superscripts do not touch the meaning line below.
        formula = ParagraphStyle("formula", parent=styles.body, leading=size * 1.55)
        return [[Paragraph(f"<b>{t(f.expression)}</b>"
                           + (f"<br/><font color='{muted}'>{t(f.meaning)}</font>"
                              if f.meaning else ""), formula)]
                for f in sheet.formulas]
    sub = ParagraphStyle("item-title", parent=styles.body, fontName=styles.fonts.bold,
                         spaceBefore=size * 0.35)
    note = ParagraphStyle("item-note", parent=styles.body, textColor=theme.color(muted),
                          leftIndent=size * 1.8)
    if key == "processes":
        numbered = ParagraphStyle("step", parent=bullet, leftIndent=size * 1.8,
                                  bulletFontName=styles.fonts.bold)
        groups = []
        for process in sheet.processes:
            rows = [Paragraph(t(process.name), sub)]
            rows += [Paragraph(t(step), numbered, bulletText=f"{n}.")
                     for n, step in enumerate(process.steps, 1)]
            if process.note:
                rows.append(Paragraph(t(process.note), note))
            groups.append(rows)
        return groups
    if key == "classifications":
        groups = []
        for item in sheet.classifications:
            head = f"{t(item.name)}" + (f"<font color='{muted}' face='{styles.fonts.regular}'>"
                                        f" · by {t(item.basis)}</font>" if item.basis else "")
            rows = [Paragraph(head, sub)]
            rows += [Paragraph(f"<b>{t(g.name)}</b>" + (f": {t(g.description)}" if g.description else ""),
                               bullet, bulletText="•") for g in item.groups]
            groups.append(rows)
        return groups
    if key == "comparisons":
        return [_comparison_rows(c, theme, styles, width, sub, t) for c in sheet.comparisons]
    raise KeyError(key)


def _comparison_rows(comparison, theme: Theme, styles: ui.Styles, width: float,
                     title_style: ParagraphStyle, t) -> list:
    """A comparison as a grid (aspect + one column per item) when the width allows,
    otherwise stacked: each aspect with one line per item.

    Each aspect is its own row, so a long comparison can split between aspects.
    """
    rows = [Paragraph(t(comparison.title), title_style)] if comparison.title else []
    columns = len(comparison.items) + 1
    accent = theme.color(theme.primary)
    cell = ParagraphStyle("cell", parent=styles.body, fontSize=styles.body.fontSize - 0.3,
                          leading=(styles.body.fontSize - 0.3) * 1.25)
    head = ParagraphStyle("cell-head", parent=cell, fontName=styles.fonts.bold, textColor=accent)
    if width / columns >= COMPARISON_MIN_COLUMN:
        aspect_w = min(width * 0.26, max(width / columns, COMPARISON_MIN_COLUMN))
        value_w = (width - aspect_w) / (columns - 1)
        widths = [aspect_w] + [value_w] * (columns - 1)
        rule = theme.color(theme.rule)

        def line(cells: list, header: bool = False) -> Table:
            style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                     ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                     ("LINEBELOW", (0, 0), (-1, -1), 0.5, rule)]
            if header:
                style.append(("BACKGROUND", (0, 0), (-1, -1), theme.color(theme.primary_tint)))
            return Table([cells], colWidths=widths, style=TableStyle(style))

        rows.append(line([Paragraph("", head)] + [Paragraph(t(i), head) for i in comparison.items],
                         header=True))
        for row in comparison.rows:
            rows.append(line([Paragraph(f"<b>{t(row.aspect)}</b>", cell)]
                             + [Paragraph(t(v) if v else "–", cell) for v in row.values]))
        return rows
    for row in comparison.rows:
        lines = [f"<b>{t(row.aspect)}</b>"] + [
            f"<font color='{theme.primary}'>{t(item)}:</font> {t(value) if value else '–'}"
            for item, value in zip(comparison.items, row.values)]
        rows.append(Paragraph("<br/>".join(lines), ParagraphStyle(
            "stacked", parent=styles.body, leftIndent=styles.body.fontSize * 0.9,
            spaceBefore=1.5)))
    return rows


def _rows(key: str, sheet: StudySheet, theme: Theme, styles: ui.Styles,
          images: list[SheetImage] | None = None, width: float | None = None) -> list:
    """Table rows for one section; empty when the section has no content.

    ``images`` placed in this section are inserted after the item they
    illustrate (``width`` is the card width rows and figures are sized to).
    """
    if key == "overview":
        return ([Paragraph(ui.rich_math(sheet.overview, styles.fonts), styles.lead)]
                if sheet.overview else [])
    section = theme.sections[key]
    padding = 2 * (6.0 * styles.scale + 1) if section.callout else 0
    inner = (width or theme.page_size[0] - 2 * theme.margin) - padding
    groups = _item_groups(key, sheet, theme, styles, inner)
    if not groups:
        return []
    placed = [image for image in images or [] if image.section == key]
    # Insert from the last position backwards so earlier positions stay valid.
    for image in sorted(placed, key=lambda i: i.after_item if i.after_item else len(groups),
                        reverse=True):
        figure = _figure(image, theme, styles, inner)
        if figure is None:
            continue
        position = len(groups) if not image.after_item else min(image.after_item, len(groups))
        groups.insert(position, [figure])
    return [row for group in groups for row in group]


def _cards(sheet: StudySheet, theme: Theme, styles: ui.Styles, keys, width: float,
           images: list[SheetImage] | None = None) -> list:
    """Cards for the given section keys that have content.

    The overview is a bare lead paragraph (no heading): it is read first and
    needs no label.
    """
    cards = []
    for key in keys:
        rows = _rows(key, sheet, theme, styles, images, width)
        if not rows:
            continue
        cards.append(rows[0] if key == "overview"
                     else ui.section_card(theme.sections[key], rows, width, theme, styles))
    return cards


def sources_text(sources: list[SourceItem]) -> str:
    """Footer text listing source files and pages, e.g. ``Sources: a.pdf (p. 2, 5)``."""
    pages: dict[str, set[int]] = {}
    for source in sources:
        entry = pages.setdefault(source.filename or "Unknown document", set())
        if source.page:
            entry.add(source.page)
    if not pages:
        return "<b>Sources:</b> course materials"
    parts = []
    for name, numbers in list(pages.items())[:MAX_SOURCE_FILES]:
        label = ui.text(name)
        if numbers:
            label += " (p. " + ", ".join(str(n) for n in sorted(numbers)) + ")"
        parts.append(label)
    more = len(pages) - MAX_SOURCE_FILES
    if more > 0:
        parts.append(f"and {more} more document" + ("s" if more != 1 else ""))
    return "<b>Sources:</b> " + " · ".join(parts)


def _subtitle(generated_at: datetime) -> str:
    """Header subtitle with the generation date."""
    return f"Study sheet · Generated {generated_at.day} {generated_at:%B %Y}"


# --------------------------------------------------------------------------- one page
def _stack_height(heights: list[float], gap: float) -> float:
    """Height of cards stacked with ``gap`` between them."""
    return sum(heights) + gap * max(0, len(heights) - 1)


def _split_columns(heights: list[float], gap: float) -> int:
    """Index splitting cards (in order) into two columns of the most similar height."""
    best, best_height = len(heights), float("inf")
    for i in range(1, len(heights)):
        tallest = max(_stack_height(heights[:i], gap), _stack_height(heights[i:], gap))
        if tallest < best_height:
            best, best_height = i, tallest
    return best


def _try_one_page(sheet: StudySheet, sources: list[SourceItem], generated_at: datetime,
                  theme: Theme, scale: float,
                  images: list[SheetImage] | None = None) -> bytes | None:
    """The one-page PDF at ``scale``, or None if the content does not fit."""
    styles = ui.make_styles(theme, scale)
    page_w, page_h = theme.page_size
    width = page_w - 2 * theme.margin
    gap = theme.gutter * (0.6 + 0.4 * scale)
    col_w = (width - theme.gutter) / 2

    buffer = io.BytesIO()
    c = pdf_canvas.Canvas(buffer, pagesize=theme.page_size)
    _set_metadata(c, sheet, theme)

    footer = None                     # study sheets show no sources line in the footer
    footer_h = ui.footer_height(footer, theme, styles, width)
    top = page_h - theme.margin
    header_h = ui.draw_header(c, theme, styles, sheet.title, _subtitle(generated_at), top, width,
                              show_brand=False)
    body_top = top - header_h - gap
    body_bottom = theme.margin + footer_h + gap * 0.6
    available = body_top - body_bottom

    overview = _cards(sheet, theme, styles, TOP_SECTIONS, width, images)
    summary = _cards(sheet, theme, styles, WIDE_SECTIONS + ("summary",), width, images)
    column_cards = _cards(sheet, theme, styles, COLUMN_SECTIONS, col_w, images)
    if len(column_cards) == 1:  # a lone card reads better full width
        column_cards = _cards(sheet, theme, styles, COLUMN_SECTIONS, width, images)

    def measure(card, w):
        return card.wrapOn(c, w, available)[1]

    overview_h = [measure(card, width) for card in overview]
    summary_h = [measure(card, width) for card in summary]
    if len(column_cards) == 1:
        left, right, split = column_cards, [], 1
        left_h, right_h = [measure(column_cards[0], width)], []
    else:
        heights = [measure(card, col_w) for card in column_cards]
        split = _split_columns(heights, gap) if column_cards else 0
        left, right = column_cards[:split], column_cards[split:]
        left_h, right_h = heights[:split], heights[split:]

    blocks = [h for h in (_stack_height(overview_h, gap),
                          max(_stack_height(left_h, gap), _stack_height(right_h, gap)),
                          _stack_height(summary_h, gap)) if h > 0]
    if _stack_height(blocks, gap) > available + 0.5:
        return None

    y = body_top
    for card, h in zip(overview, overview_h):
        card.drawOn(c, theme.margin, y - h)
        y -= h + gap
    column_x = (theme.margin, theme.margin + col_w + theme.gutter)
    lowest = y
    for x, cards, heights in ((column_x[0], left, left_h), (column_x[1], right, right_h)):
        cy = y
        for card, h in zip(cards, heights):
            card.drawOn(c, x, cy - h)
            cy -= h + gap
        lowest = min(lowest, cy)
    y = lowest
    for card, h in zip(summary, summary_h):
        card.drawOn(c, theme.margin, y - h)
        y -= h + gap

    ui.draw_footer(c, theme, styles, footer, 1, 1, width)
    c.showPage()
    c.save()
    return buffer.getvalue()


# --------------------------------------------------------------------------- several pages
class _CountingDoc(BaseDocTemplate):
    """Doc template that records how many pages were produced."""
    pages = 0

    def afterPage(self):
        """Count each finished page."""
        self.pages = self.page


def _multi_page(sheet: StudySheet, sources: list[SourceItem], generated_at: datetime,
                theme: Theme, images: list[SheetImage] | None = None) -> tuple[bytes, int]:
    """Two-column layout across as many pages as the content needs, at full size.

    The overview (and the learning objectives, when they are short enough)
    spans both columns under the title on the first page; the sections then
    flow down the left column and on into the right one, page after page (a
    long section continues with its heading repeated).
    """
    styles = ui.make_styles(theme, 1.0)
    page_w, page_h = theme.page_size
    width = page_w - 2 * theme.margin
    col_w = (width - theme.gutter) / 2
    footer = None                     # study sheets show no sources line in the footer
    probe = pdf_canvas.Canvas(io.BytesIO(), pagesize=theme.page_size)
    footer_h = ui.footer_height(footer, theme, styles, width)
    header_h = ui.draw_header(probe, theme, styles, sheet.title, _subtitle(generated_at),
                              page_h - theme.margin, width, show_brand=False)
    bottom = theme.margin + footer_h + theme.gutter * 0.6
    first_top = page_h - theme.margin - header_h - theme.gutter
    gap = theme.gutter * 0.8
    top_keys: tuple[str, ...] = TOP_SECTIONS
    top_cards = _cards(sheet, theme, styles, top_keys, width, images)
    top_h = sum(card.wrapOn(probe, width, page_h)[1] for card in top_cards) + gap * max(
        0, len(top_cards) - 1)
    if top_h > (first_top - bottom) * 0.4:      # long objectives would crowd page one
        top_keys = ("overview",)
        top_cards = _cards(sheet, theme, styles, top_keys, width, images)
        top_h = sum(card.wrapOn(probe, width, page_h)[1] for card in top_cards)
    top_h = top_h + 2 if top_cards else 0
    columns_top = first_top - (top_h + gap if top_cards else 0)
    flow_keys = (tuple(k for k in TOP_SECTIONS if k not in top_keys) + COLUMN_SECTIONS
                 + WIDE_SECTIONS + ("summary",))

    def column_frames(top: float) -> list[Frame]:
        return [Frame(theme.margin + i * (col_w + theme.gutter), bottom, col_w, top - bottom,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
                for i in (0, 1)]

    def build(total: int) -> tuple[bytes, int]:
        buffer = io.BytesIO()
        doc = _CountingDoc(buffer, pagesize=theme.page_size, leftMargin=theme.margin,
                           rightMargin=theme.margin, topMargin=theme.margin,
                           bottomMargin=bottom, title=sheet.title, author=theme.brand_name)

        def first(c, d):
            _set_metadata(c, sheet, theme)
            ui.draw_header(c, theme, styles, sheet.title, _subtitle(generated_at),
                           page_h - theme.margin, width, show_brand=False)
            ui.draw_footer(c, theme, styles, footer, d.page, total, width)

        def later(c, d):
            ui.draw_footer(c, theme, styles, footer, d.page, total, width)

        first_frames = column_frames(columns_top)
        if top_cards:
            first_frames.insert(0, Frame(theme.margin, columns_top + gap, width,
                                         top_h, leftPadding=0, rightPadding=0,
                                         topPadding=0, bottomPadding=0))
        doc.addPageTemplates([PageTemplate("first", first_frames, onPage=first),
                              PageTemplate("later", column_frames(page_h - theme.margin),
                                           onPage=later)])
        story = [NextPageTemplate("later")]
        if top_cards:                      # fresh flowables per build pass
            for i, card in enumerate(_cards(sheet, theme, styles, top_keys, width, images)):
                story += ([Spacer(1, gap)] if i else []) + [card]
            story.append(FrameBreak())
        for card in _cards(sheet, theme, styles, flow_keys, col_w, images):
            story += [card, Spacer(1, theme.gutter * 0.8)]
        doc.build(story)
        return buffer.getvalue(), doc.pages

    _, pages = build(0)
    return build(pages)


# --------------------------------------------------------------------------- entry point
def _set_metadata(c, sheet: StudySheet, theme: Theme) -> None:
    """PDF document properties."""
    c.setTitle(sheet.title)
    c.setAuthor(theme.brand_name)
    c.setSubject("Study sheet")
    c.setCreator(theme.brand_name)


def render_study_sheet(sheet: StudySheet, sources: list[SourceItem],
                       generated_at: datetime | None = None,
                       theme: Theme = DEFAULT_THEME,
                       figures: list[SheetImage] | None = None) -> RenderResult:
    """Render ``sheet`` to PDF bytes, on one page when it fits at a readable size.

    ``figures`` are document images (already access-checked by the caller)
    placed inside their sections.
    """
    generated_at = generated_at or datetime.now()
    for scale in SCALES:
        if theme.body_size * scale < theme.min_body_size - 1e-6:
            break
        pdf = _try_one_page(sheet, sources, generated_at, theme, scale, figures)
        if pdf is not None:
            return RenderResult(pdf, 1, scale)
    pdf, pages = _multi_page(sheet, sources, generated_at, theme, figures)
    logger.info("pdf.study_sheet.multi_page pages=%s figures=%s", pages, len(figures or []))
    return RenderResult(pdf, pages, 1.0)
