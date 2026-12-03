"""Extract plain text from uploaded course documents, keeping page/slide numbers, headings and images."""
from collections import Counter
import hashlib
from io import BytesIO
import logging
from pathlib import Path
import re
import fitz
from docx import Document
from docx.text.paragraph import Paragraph as DocxParagraph
from pptx import Presentation
from app.config import get_settings

logger = logging.getLogger(__name__)

# File types the backend can index. The upload endpoints validate against this too.
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".pptx", ".txt", ".md"})

# PDF heading detection: a short line set noticeably larger than the body text.
_PDF_HEADING_SCALE = 1.2
_HEADING_MAX_WORDS = 15
_HEADING_MAX_CHARS = 200
_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
# PDF running headers/footers: lines in the top/bottom band of the page that repeat
# on at least half the pages of a document this long.
_RUNNING_BAND = 0.08
_RUNNING_MIN_PAGES = 3
# Embedded images: a caption line near the image, and a cap on candidates per
# document (document_images filters size/repeats further before storing).
_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|table|diagram|chart|graph|illustration)\s*[\dIVX]*[.:)\-\s]",
                      re.IGNORECASE)
_CAPTION_MAX_CHARS = 200
# Office tools fill missing alt text with the file name ("image.png"): not a caption.
_FILE_NAME = re.compile(r"^[\w\-. ]+\.(?:png|jpe?g|gif|bmp|tiff?|emf|wmf|svg|webp)$", re.IGNORECASE)
MAX_IMAGE_CANDIDATES = 400

# Vector-drawn PDF figures (charts and diagrams made of paths, not pictures) are
# rendered to PNG when a figure caption has no picture. Tables are excluded:
# their content is already extracted as text.
_FIGURE_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|diagram|chart|graph|illustration)\s*[\dIVX]*(?:[.:)\-\s]|$)",
                             re.IGNORECASE)
_FIGURE_SEARCH_GAP = 60.0      # pt between a caption and the first drawing of its figure
_FIGURE_JOIN_GAP = 15.0        # pt between drawings of the same figure
_FIGURE_LABEL_MARGIN = 20.0    # pt around the drawings where labels (axis titles, legends) count
_FIGURE_MARGIN = 4.0           # pt added around the rendered region
_FIGURE_MIN_W, _FIGURE_MIN_H = 100.0, 60.0
_FIGURE_MAX_PAGE_SHARE = 0.9
_FIGURE_MIN_PATH_ITEMS = 3
_FIGURE_ZOOM = 2.0
_FIGURE_MAX_PIXELS_SIDE = 1600   # same as document_images.MAX_SIDE
_BODY_LINE_MIN_WORDS = 8
_MAX_FIGURES_PER_PAGE = 10


class DocumentParseError(ValueError):
    """The file could not be read, is too long, or contains no extractable text."""


class _Images:
    """Collects embedded image occurrences for one document, in reading order."""

    def __init__(self) -> None:
        self.count = 0
        self.skipped: list[dict] = []    # occurrences that could not be read at all (diagnostics)

    def make(self, data: bytes, offset: int, caption: str | None, page: int | None, *,
             bbox: tuple | None = None, method: str = "embedded",
             page_share: float | None = None, evidence: bool = False) -> dict | None:
        """One occurrence; ``offset`` is its character position in the section text.

        ``bbox`` is the image's position on the page/slide in points
        (x0, y0, x1, y1), ``method`` how it was obtained (``embedded``,
        ``rendered_vector``, ``vision_region``) and ``page_share`` the share of
        the page it covers (to recognise full-page backgrounds). ``evidence`` is
        True when the caption is a real figure caption or alt text (not a
        fallback such as a slide title): the image belongs to a described
        figure, so size filtering must not drop it.
        """
        if not data:
            self.skipped.append({"page": page, "reason": "no_image_data", "count": 1, "method": method})
            return None
        if self.count >= MAX_IMAGE_CANDIDATES:
            self.skipped.append({"page": page, "reason": "document_image_limit", "count": 1, "method": method})
            return None
        self.count += 1
        caption = " ".join((caption or "").split())[:_CAPTION_MAX_CHARS] or None
        occurrence = {"ref": self.count, "hash": hashlib.sha256(data).hexdigest(), "data": data,
                      "offset": offset, "caption": caption, "page": page, "method": method}
        if bbox is not None:
            occurrence["bbox"] = [round(float(v), 1) for v in bbox]
        if page_share is not None:
            occurrence["page_share"] = round(float(page_share), 3)
        if evidence and caption:
            occurrence["caption_evidence"] = True
        return occurrence


def _pdf_image_bytes(pdf, block: dict, xrefs: dict[int, tuple[int, int]]) -> bytes:
    """The picture of a PDF image block as PNG, with its transparency mask applied.

    ``get_text("dict")`` gives the raw image without its soft mask, so a
    PowerPoint drop shadow (black pixels shaped by a mask) or a transparent
    logo comes out as an opaque black box. Decoding the image object by xref
    applies the mask and converts unusual colour spaces (CMYK, indexed, ICC)
    and encodings (JPX, JBIG2, CCITT) through MuPDF. Inline images (no xref)
    and any decoding failure fall back to the block's own bytes.
    """
    xref, smask = xrefs.get(block.get("number"), (0, 0))
    if xref:
        try:
            pixmap = fitz.Pixmap(pdf, xref)
            if pixmap.alpha:
                pixmap = fitz.Pixmap(pixmap, 0)                       # drop alpha before masking
            if pixmap.colorspace is not None and pixmap.colorspace.n not in (1, 3):
                pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
            if smask:
                mask = fitz.Pixmap(pdf, smask)
                if (mask.width, mask.height) == (pixmap.width, pixmap.height):
                    pixmap = fitz.Pixmap(pixmap, mask)
            return pixmap.tobytes("png")
        except Exception:
            logger.debug("document.pdf.image_decode_fallback xref=%s", xref, exc_info=True)
    return block.get("image") or b""


def _pdf_block_xrefs(pdf, page) -> dict[int, tuple[int, int]]:
    """Image block number -> (xref, soft-mask xref) for a page (nested Form XObjects included)."""
    masks = {}
    try:
        masks = {entry[0]: entry[1] for entry in page.get_images(full=True)}
    except Exception:
        logger.debug("document.pdf.image_list_failed page=%s", page.number + 1, exc_info=True)
    found = {}
    try:
        for info in page.get_image_info(xrefs=True):
            xref = int(info.get("xref") or 0)
            if xref:
                found[info.get("number")] = (xref, int(masks.get(xref) or 0))
    except Exception:
        logger.debug("document.pdf.image_info_failed page=%s", page.number + 1, exc_info=True)
    return found


def _section(page: int | None, text: str, heading: str | None, images: list[dict] | None = None) -> dict:
    """One section; ``heading`` and ``images`` are included only when present."""
    section = {"page": page, "text": text}
    if heading:
        section["heading"] = heading[:_HEADING_MAX_CHARS]
    if images:
        section["images"] = images
    return section


def _alt_text(values: list[str]) -> str | None:
    """The first real alt text (not blank, not just a file name)."""
    for value in values:
        value = value.strip()
        if value and not _FILE_NAME.match(value):
            return value
    return None


def _looks_like_heading(text: str) -> bool:
    words = text.split()
    return 0 < len(words) <= _HEADING_MAX_WORDS and any(ch.isalpha() for ch in text)


def _caption_index_near(items: list[tuple], position: int) -> int | None:
    """Index of the "Figure 3: ..."-style line just after (preferred) or before an image."""
    after = [i for i in range(position + 1, min(len(items), position + 4))
             if items[i][0] == "text" and items[i][1]]
    before = [i for i in range(position - 1, max(0, position - 2) - 1, -1)
              if items[i][0] == "text" and items[i][1]]
    for i in after + before:
        if _CAPTION.match(items[i][1]):
            return i
    return None


_CAPTION_CONTINUATION_LINES = 3


def _caption_near(items: list[tuple], position: int) -> str | None:
    """A "Figure 3: ..."-style caption just after (preferred) or before an image.

    Books often put only the label on the first line ("Figure 7.5") and the
    description on the next ones ("POP blind rivet: standard open type"), so
    up to 3 following lines of the same text block are included. Without them
    the model only sees "Figure 7.5" and cannot tell what the figure shows.
    """
    index = _caption_index_near(items, position)
    if index is None:
        return None
    parts = [items[index][1]]
    for item in items[index + 1:index + 1 + _CAPTION_CONTINUATION_LINES]:
        if item[0] != "text" or not item[1] or _CAPTION.match(item[1]):
            break                       # block boundary, an image, or the next caption
        if len(" ".join(parts + [item[1]])) > _CAPTION_MAX_CHARS:
            break
        parts.append(item[1])
    return " ".join(parts)


def _path_bounds(drawing: dict):
    """Bounding box of a drawing's path items.

    Computed from the points, because the ``rect`` PyMuPDF reports for a path
    made of several separate lines can miss some of them (e.g. a chart axis).
    """
    points = []
    for item in drawing.get("items") or []:
        for value in item[1:]:
            if isinstance(value, fitz.Point):
                points.append(value)
            elif isinstance(value, fitz.Rect):
                points += [value.tl, value.br]
            elif isinstance(value, fitz.Quad):
                points += [value.ul, value.ur, value.ll, value.lr]
    if not points:
        rect = drawing.get("rect")
        return fitz.Rect(rect) if rect is not None else None
    return fitz.Rect(min(p.x for p in points), min(p.y for p in points),
                     max(p.x for p in points), max(p.y for p in points))


def _figure_drawings(page) -> list[tuple]:
    """``(rect, path item count)`` of the page's drawings, without page furniture.

    Furniture: thin rules spanning most of the page width (header/footer lines)
    and borders covering most of the page.
    """
    width, area = page.rect.width, page.rect.width * page.rect.height
    drawings = []
    for drawing in page.get_drawings():
        rect = _path_bounds(drawing)
        if rect is None:
            continue
        if rect.is_empty and rect.width == 0 and rect.height == 0:
            continue
        if min(rect.width, rect.height) < 2 and rect.width > 0.8 * width:
            continue
        if rect.width * rect.height > _FIGURE_MAX_PAGE_SHARE * area:
            continue
        drawings.append((rect, len(drawing.get("items") or [])))
    return drawings


def _union(a, b):
    """Bounding box of two rects. Unlike ``Rect | Rect`` it keeps zero-height or
    zero-width rects (a horizontal axis line is "empty" to PyMuPDF)."""
    return fitz.Rect(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))


def _gap(a, b) -> float:
    """Distance between two rects (0 when they touch or overlap)."""
    dx = max(0.0, max(a.x0, b.x0) - min(a.x1, b.x1))
    dy = max(0.0, max(a.y0, b.y0) - min(a.y1, b.y1))
    return max(dx, dy)


def _inside_share(inner, outer) -> float:
    """Share of ``inner``'s area that lies inside ``outer``."""
    area = inner.width * inner.height
    if area <= 0:
        return 1.0 if outer.contains(inner.tl) and outer.contains(inner.br) else 0.0
    overlap = fitz.Rect(inner) & outer
    return 0.0 if overlap.is_empty else overlap.width * overlap.height / area


def _figure_region(page, caption_rect, drawings, body_lines) -> tuple | None:
    """The union of the drawings forming the figure next to a caption, or None.

    Looks above the caption first (where this kind of book puts figures), then
    below. Starts from the drawing nearest the caption in the same column and
    adds drawings within a small gap, never growing over a body-text line.
    The column is the caption's width widened by the body lines that overlap it
    horizontally: the full text width on a one-column page, one column otherwise
    (a caption like "FIGURE 2.4" alone is much narrower than its figure).
    """
    column = fitz.Rect(caption_rect.x0 - 20, 0, caption_rect.x1 + 20, page.rect.height)
    for line in body_lines:
        if line.x0 < caption_rect.x1 and line.x1 > caption_rect.x0:
            column = fitz.Rect(min(column.x0, line.x0 - 20), 0, max(column.x1, line.x1 + 20),
                               page.rect.height)

    def in_column(rect) -> bool:
        centre = (rect.x0 + rect.x1) / 2
        overlap = min(rect.x1, column.x1) - max(rect.x0, column.x0)
        return column.x0 <= centre <= column.x1 or overlap >= 0.5 * max(rect.width, 1)

    for above in (True, False):
        side = [(rect, count) for rect, count in drawings if in_column(rect) and (
            rect.y1 <= caption_rect.y0 + 2 if above else rect.y0 >= caption_rect.y1 - 2)]
        if not side:
            continue
        def distance(entry):
            rect = entry[0]
            return caption_rect.y0 - rect.y1 if above else rect.y0 - caption_rect.y1
        seed = min(side, key=distance)
        if distance(seed) > _FIGURE_SEARCH_GAP:
            continue
        region, items, members = fitz.Rect(seed[0]), seed[1], [seed]
        grown = True
        while grown:
            grown = False
            for entry in side:
                if any(entry is m for m in members) or _gap(entry[0], region) > _FIGURE_JOIN_GAP:
                    continue
                candidate = _union(region, entry[0])
                if any(_inside_share(line, candidate) > 0.5 for line in body_lines):
                    continue
                region, items, grown = candidate, items + entry[1], True
                members.append(entry)
        if (items >= _FIGURE_MIN_PATH_ITEMS and region.width >= _FIGURE_MIN_W
                and region.height >= _FIGURE_MIN_H):
            return region, above
    return None


def _render_figure(page, region) -> bytes:
    """PNG of a page region at 2x, scaled down so the longest side stays within 1600 px."""
    longest = max(region.width, region.height, 1.0)
    zoom = min(_FIGURE_ZOOM, _FIGURE_MAX_PIXELS_SIDE / longest)
    pixmap = page.get_pixmap(clip=region, matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return pixmap.tobytes("png")


def _vector_figures(page, items: list[tuple], page_number: int, images: "_Images") -> list[tuple]:
    """Add rendered vector figures to a page's reading-order ``items``.

    A figure caption ("Figure 2 ...", not "Table") that no picture already uses
    gets its nearby drawings rendered as an image, inserted just before the
    caption line so it is anchored like an embedded picture. A picture lying
    inside such a region (a raster with vector annotations) is replaced by the
    rendered region. Label text stays in the page text. Failures are logged
    per figure and never stop parsing. Rotated pages are skipped.
    """
    captions = [i for i, item in enumerate(items)
                if item[0] == "text" and item[1] and _FIGURE_CAPTION.match(item[1])]
    if not captions or images.count >= MAX_IMAGE_CANDIDATES:
        return items
    if page.rotation:
        # Text and drawing coordinates don't line up on rotated (landscape) pages;
        # rendering a guessed region could show the wrong part of the page.
        return items
    try:
        drawings = _figure_drawings(page)
    except Exception:
        logger.warning("document.vector_figures.drawings_failed page=%s", page_number, exc_info=True)
        return items
    if not drawings:
        return items

    rasters = {i: _caption_index_near(items, i) for i, item in enumerate(items) if item[0] == "image"}
    text_lines = [(i, item) for i, item in enumerate(items) if item[0] == "text" and item[1]]
    page_area = page.rect.width * page.rect.height
    inserts: dict[int, dict] = {}
    dropped: set[int] = set()
    for index in captions[:_MAX_FIGURES_PER_PAGE]:
        caption_rect = fitz.Rect(items[index][3])
        body_lines = [fitz.Rect(item[3]) for i, item in text_lines if i != index
                      and len(item[1].split()) >= _BODY_LINE_MIN_WORDS
                      and fitz.Rect(item[3]).width >= 0.5 * caption_rect.width]
        found = _figure_region(page, caption_rect, drawings, body_lines)
        if found is None:
            continue
        region, _ = found
        # Labels and legends next to the drawings belong to the figure.
        reach = fitz.Rect(region.x0 - _FIGURE_LABEL_MARGIN, region.y0 - _FIGURE_LABEL_MARGIN,
                          region.x1 + _FIGURE_LABEL_MARGIN, region.y1 + _FIGURE_LABEL_MARGIN)
        for i, item in text_lines:
            line = fitz.Rect(item[3])
            if (i != index and not _FIGURE_CAPTION.match(item[1])
                    and len(item[1].split()) < _BODY_LINE_MIN_WORDS and _inside_share(line, reach) > 0.6):
                region = _union(region, line)
        region = (region + (-_FIGURE_MARGIN, -_FIGURE_MARGIN, _FIGURE_MARGIN, _FIGURE_MARGIN)) & page.rect
        if region.width * region.height > _FIGURE_MAX_PAGE_SHARE * page_area:
            continue
        inside = [i for i in rasters if i not in dropped and items[i][1].get("bbox")
                  and _inside_share(fitz.Rect(items[i][1]["bbox"]), region) > 0.8]
        if any(caption == index for i, caption in rasters.items() if i not in inside):
            continue                       # a picture outside the drawings already has this caption
        if images.count + len(inserts) >= MAX_IMAGE_CANDIDATES:
            break
        try:
            png = _render_figure(page, region)
        except Exception:
            logger.warning("document.vector_figures.render_failed page=%s", page_number, exc_info=True)
            continue
        dropped.update(inside)
        inserts[index] = {"image": png, "bbox": tuple(region), "rendered": True}

    if not inserts:
        return items
    result: list[tuple] = []
    for i, item in enumerate(items):
        if i in dropped:
            continue
        if i in inserts:
            result.append(("image", inserts[i]))
        result.append(item)
    return result


def _margin_key(text: str) -> str:
    """Compare running headers/footers ignoring digits: "Page 3 of 9" == "Page 4 of 9"."""
    return re.sub(r"\d+", "#", " ".join(text.lower().split()))


def _strip_running_lines(pages: list[list[tuple]], heights: list[float]) -> list[list[tuple]]:
    """Remove page headers and footers (course code, lecturer, "Page n") repeated across pages.

    A line is removed only when it sits in the top or bottom band of the page,
    is not larger than body text (so slide titles and headings stay), and the
    same line (digits ignored) appears on at least half of the pages of a
    document of at least _RUNNING_MIN_PAGES pages.
    """
    if len(pages) < _RUNNING_MIN_PAGES:
        return pages
    sizes: Counter = Counter()
    for items in pages:
        for item in items:
            if item[0] == "text" and item[1]:
                sizes[round(item[2], 1)] += len(item[1])
    body_size = sizes.most_common(1)[0][0] if sizes else 0.0

    def in_margin(item: tuple, height: float) -> bool:
        if item[0] != "text" or not item[1] or item[3] is None or not height:
            return False
        if body_size and item[2] > body_size * 1.05:
            return False
        top, bottom = item[3][1], item[3][3]
        return bottom <= height * _RUNNING_BAND or top >= height * (1 - _RUNNING_BAND)

    seen: Counter = Counter()
    for items, height in zip(pages, heights):
        seen.update({_margin_key(item[1]) for item in items if in_margin(item, height)})
    repeated = {key for key, count in seen.items() if count * 2 >= len(pages)}
    if not repeated:
        return pages
    return [[item for item in items if not (in_margin(item, height) and _margin_key(item[1]) in repeated)]
            for items, height in zip(pages, heights)]


class _Ocr:
    """OCR for PDF pages without a text layer (scans), via PyMuPDF and Tesseract.

    Off unless ``PDF_OCR_ENABLED``. At most ``PDF_OCR_MAX_PAGES`` pages per
    document are recognised. If Tesseract is missing or fails, OCR is switched
    off for the rest of the document and ``unavailable`` is set, so the caller
    can say why no text was found. Never used for pages that already have text.
    """

    def __init__(self, settings) -> None:
        self.enabled = bool(settings.pdf_ocr_enabled)
        self.language = settings.pdf_ocr_language
        self.dpi = max(72, int(settings.pdf_ocr_dpi))
        self.max_pages = max(0, int(settings.pdf_ocr_max_pages))
        self.pages: list[int] = []               # page numbers that were recognised
        self.skipped = 0                         # scanned pages over the page cap
        self.unavailable = False

    def blocks(self, page, page_number: int) -> list[dict] | None:
        """The page's text blocks from OCR, or None when OCR is off, capped or failing."""
        if not self.enabled or self.unavailable:
            return None
        if len(self.pages) >= self.max_pages:
            self.skipped += 1
            return None
        try:
            textpage = page.get_textpage_ocr(language=self.language, dpi=self.dpi, full=True)
            blocks = page.get_text("dict", textpage=textpage).get("blocks", [])
        except Exception:
            logger.warning("document.pdf.ocr_unavailable page=%s", page_number, exc_info=True)
            self.unavailable = True
            return None
        self.pages.append(page_number)
        # Only text: the scanned page itself is not a figure.
        return [block for block in blocks if block.get("type") == 0]


def _has_text(blocks: list[dict]) -> bool:
    return any(span.get("text", "").strip()
               for block in blocks if block.get("type") == 0
               for line in block.get("lines", []) for span in line.get("spans", []))


def _pdf_sections(pdf, max_pages: int, images: _Images, ocr: _Ocr | None = None) -> list[dict]:
    """One section per page, split further where a heading starts, with image positions.

    A page without a text layer is recognised with ``ocr`` when it is enabled.
    Running headers and footers are removed first (see _strip_running_lines).
    Headings are lines whose font is at least 1.2x the document's most common
    (body) size. The current heading carries over to the following pages.
    """
    pages: list[list[tuple]] = []
    heights: list[float] = []
    sizes: Counter = Counter()
    for n, page in enumerate(pdf, 1):
        if n > max_pages:
            raise DocumentParseError(f"PDF exceeds the {max_pages}-page limit.")
        # ("text", line, size, bbox) | ("text", "", 0.0, None) block boundary | ("image", block)
        items: list[tuple] = []
        page_blocks = page.get_text("dict").get("blocks", [])
        if ocr is not None and not _has_text(page_blocks):
            page_blocks = ocr.blocks(page, n) or page_blocks
        xrefs = _pdf_block_xrefs(pdf, page)
        page_area = max(1.0, page.rect.width * page.rect.height)
        for block in page_blocks:
            if block.get("type") == 1:
                bbox = fitz.Rect(block.get("bbox") or (0, 0, 0, 0))
                items.append(("image", {**block, "image": _pdf_image_bytes(pdf, block, xrefs),
                                        "page_share": abs(bbox.width * bbox.height) / page_area}))
                continue
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
                if not spans:
                    continue
                text = "".join(span["text"] for span in line["spans"]).strip()
                size = max(float(span.get("size", 0)) for span in spans)
                items.append(("text", text, size, tuple(line.get("bbox") or (0, 0, 0, 0))))
            if items and items[-1][0] == "text" and items[-1][1]:
                items.append(("text", "", 0.0, None))      # block boundary
        pages.append(_vector_figures(page, items, n, images))
        heights.append(float(page.rect.height))

    pages = _strip_running_lines(pages, heights)
    for items in pages:
        for item in items:
            if item[0] == "text" and item[1]:
                sizes[round(item[2], 1)] += len(item[1])

    body_size = sizes.most_common(1)[0][0] if sizes else 0.0
    sections: list[dict] = []
    heading: str | None = None
    for n, items in enumerate(pages, 1):
        lines: list[str] = []
        placed: list[tuple[int, dict]] = []      # (line position, image block)

        def flush() -> None:
            raw = "\n".join(lines)
            lead = len(raw) - len(raw.lstrip())
            text = raw.strip()
            found = []
            for line_count, (block, caption) in placed:
                offset = len("\n".join(lines[:line_count])) - lead
                occurrence = images.make(block.get("image") or b"", min(max(offset, 0), len(text)),
                                         caption, n, bbox=block.get("bbox"),
                                         method="rendered_vector" if block.get("rendered") else "embedded",
                                         page_share=block.get("page_share"), evidence=bool(caption))
                if occurrence:
                    found.append(occurrence)
            if text or found:
                sections.append(_section(n, text, heading, found))
            lines.clear()
            placed.clear()

        # True while the lines since the last heading are all heading lines: a title
        # wrapped over several lines ("Chapter 3" / "Clinical and Social" / "on
        # Pharmacy Services") is one heading, not three. Never continues across pages.
        in_heading = False
        for position, item in enumerate(items):
            if item[0] == "image":
                placed.append((len(lines), (item[1], _caption_near(items, position))))
                in_heading = False
                continue
            _, text, size, _bbox = item
            if not text:
                lines.append("")
                continue
            if body_size and size >= body_size * _PDF_HEADING_SCALE and _looks_like_heading(text):
                if in_heading and heading:
                    heading = f"{heading} {text}"
                else:
                    flush()
                    heading = text
                in_heading = True
            else:
                in_heading = False
            lines.append(text)
        flush()
    # A page with images but no text still anchors its images; drop text-less
    # sections only after images were collected.
    return [s for s in sections if s["text"] or s.get("images")]


def _table_rows(table) -> list[str]:
    """Table rows as ``a | b | c``; a merged cell (repeated by python-docx) is written once."""
    rows = []
    for row in table.rows:
        cells, seen = [], set()
        for cell in row.cells:
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            cells.append(" ".join(cell.text.split()))
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _table_groups(rows: list[str]) -> list[str]:
    """A table as one text, or as row groups that fit a chunk, each starting with the header row.

    The first row is taken as the header. Repeating it keeps the column names
    next to every row a chunk retrieves, instead of only in the first chunk.
    """
    size = max(200, get_settings().chunk_size)          # the chunker's effective size
    if len("\n".join(rows)) <= size or len(rows) < 3:
        return ["\n".join(rows)] if rows else []
    header, groups, current = rows[0], [], [rows[0]]
    for row in rows[1:]:
        if len(current) > 1 and len("\n".join(current + [row])) > size:
            groups.append("\n".join(current))
            current = [header]
        current.append(row)
    groups.append("\n".join(current))
    return groups


def _docx_sections(doc, images: _Images) -> list[dict]:
    """Paragraphs split at Heading/Title styles; tables (rows as ``a | b | c``) and inline
    images stay where they appear in the document."""
    sections: list[dict] = []
    heading: str | None = None
    parts: list[str] = []
    found: list[dict] = []

    def flush() -> None:
        if parts or found:
            sections.append(_section(None, "\n".join(parts), heading, list(found)))
            parts.clear()
            found.clear()

    def pictures(element, text: str) -> list[dict]:
        """Pictures in an element: DrawingML (inline and floating) and legacy VML."""
        alt = _alt_text(element.xpath(".//wp:docPr/@descr"))
        r_ids = list(element.xpath(".//a:blip/@r:embed"))
        try:
            r_ids += list(element.xpath(".//v:imagedata/@r:id"))
        except Exception:                # no VML namespace registered in this python-docx
            pass
        result = []
        for r_id in dict.fromkeys(r_ids):
            part = doc.part.related_parts.get(r_id)
            caption = text if text and _CAPTION.match(text) else alt
            occurrence = images.make(getattr(part, "blob", b""), len("\n".join(parts)), caption, None,
                                     evidence=bool(caption))
            if occurrence:
                result.append(occurrence)
        return result

    for block in doc.iter_inner_content():
        if not isinstance(block, DocxParagraph):
            # A table is its own section (or several, see _table_groups) under the
            # current heading, so a chunk never holds rows without their header.
            flush()
            groups = _table_groups(_table_rows(block))
            # Pictures inside table cells belong to the table's (first) section.
            table_images = pictures(block._tbl, "")
            for g, group in enumerate(groups):
                sections.append(_section(None, group, heading,
                                         [dict(i, offset=len(group)) for i in table_images] if g == 0 else None))
            if table_images and not groups:
                sections.append(_section(None, "", heading, table_images))
            continue
        paragraph = block
        text = paragraph.text.strip()
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        if text and (style.startswith("Heading") or style == "Title"):
            flush()
            heading = text
        if text:
            parts.append(text)
        found.extend(pictures(paragraph._p, text))
    flush()
    return sections


_EMU_PER_POINT = 12700


def _pptx_shapes(shapes):
    """Every shape of a slide in z-order, with the members of group shapes (recursively)."""
    for shape in shapes:
        members = getattr(shape, "shapes", None)
        if members is not None and shape.__class__.__name__ == "GroupShape":
            yield from _pptx_shapes(members)
        else:
            yield shape


def _pptx_bbox(shape) -> tuple | None:
    """A shape's position on the slide in points, or None when unknown."""
    try:
        left, top, width, height = shape.left, shape.top, shape.width, shape.height
    except Exception:
        return None
    if None in (left, top, width, height):
        return None
    return (left / _EMU_PER_POINT, top / _EMU_PER_POINT,
            (left + width) / _EMU_PER_POINT, (top + height) / _EMU_PER_POINT)


def _pptx_sections(pres, images: _Images) -> list[dict]:
    """One section per slide (text frames and tables); the slide title is the heading."""
    sections: list[dict] = []
    slide_area = max(1.0, (pres.slide_width or 0) * (pres.slide_height or 0) / _EMU_PER_POINT ** 2)
    for n, slide in enumerate(pres.slides, 1):
        title_shape = slide.shapes.title
        title = " ".join(title_shape.text.split()) if title_shape is not None else ""
        parts: list[str] = []
        found: list[dict] = []
        for shape in _pptx_shapes(slide.shapes):        # grouped pictures/text included
            if getattr(shape, "has_text_frame", False) and shape.text.strip():
                parts.append(shape.text.strip())
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            try:
                blob = shape.image.blob          # pictures and picture placeholders
            except (AttributeError, ValueError, KeyError):
                continue
            alt = _alt_text(shape._element.xpath(".//p:cNvPr/@descr"))
            caption = alt or title                  # the slide title is only a fallback label
            bbox = _pptx_bbox(shape)
            share = (abs((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / slide_area) if bbox else None
            occurrence = images.make(blob, len("\n".join(parts)), caption, n, bbox=bbox, page_share=share,
                                     evidence=bool(alt))
            if occurrence:
                found.append(occurrence)
        if parts or found:
            sections.append(_section(n, "\n".join(parts), title, found))
    return sections


def _markdown_sections(text: str) -> list[dict]:
    """Split Markdown at ``#`` headings; each section keeps its heading line.

    ``#`` lines inside fenced code blocks (``` or ~~~) are code comments, not headings.
    """
    sections: list[dict] = []
    heading: str | None = None
    lines: list[str] = []
    fence: str | None = None                    # the open fence's marker, e.g. "```"

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(_section(None, body, heading))
        lines.clear()

    for line in text.splitlines():
        marker = _MD_FENCE.match(line)
        if marker:
            if fence is None:
                fence = marker.group(1)
            elif marker.group(1).startswith(fence) and not line.strip()[len(marker.group(1)):].strip():
                fence = None                    # a closing fence has no info string
        match = None if fence or marker else _MD_HEADING.match(line)
        if match:
            flush()
            heading = match.group(1)
        lines.append(line)
    flush()
    return sections


def extract_sections(filename: str, content: bytes) -> list[dict]:
    """``extract_document`` without the skipped-image report."""
    return extract_document(filename, content)[0]


def extract_document(filename: str, content: bytes) -> tuple[list[dict], list[dict]]:
    """Return ``(sections, skipped_images)``; see below for the sections.

    ``skipped_images`` lists image occurrences that could not be read at all
    (``{"page", "reason", "method"}``), for the image diagnostics.

    Sections: the document's text as ``[{"page", "text", "heading"?, "images"?}, ...]``.

    - PDF: one section per page with text (PyMuPDF), up to ``MAX_PAGES``, split
      where a larger-font heading starts. Pages without a text layer are
      recognised with Tesseract when ``PDF_OCR_ENABLED`` (see _Ocr).
    - PPTX: one section per slide, including text frames and table rows; the
      slide title (if any) is the heading.
    - DOCX: paragraphs split at Heading/Title styles; each table is its own section
      (rows as ``a | b | c``) in document order, split into row groups that repeat
      the header row when it is longer than one chunk.
    - MD: split at ``#`` headings. TXT: a single section. Both decoded as UTF-8
      (a BOM is ignored).

    ``heading`` is present only when the document provides one. ``images`` lists
    embedded images (PDF, DOCX, PPTX) as ``{"ref", "hash", "data", "offset",
    "caption", "page", "method", "bbox"?, "page_share"?}``, where ``offset`` is
    the image's character position in ``text``; see document_images for
    filtering and storage. Raises
    DocumentParseError for unsupported types, parser failures, the page limit,
    or when no text is found (the message says whether OCR was off or unavailable).
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError("Supported formats: PDF, DOCX, PPTX, TXT, MD.")
    settings = get_settings()
    images = _Images()
    ocr = _Ocr(settings)
    sections = []
    try:
        if ext == ".pdf":
            with fitz.open(stream=content, filetype="pdf") as pdf:
                sections = _pdf_sections(pdf, settings.max_pages, images, ocr)
            if ocr.pages or ocr.skipped:
                logger.info("document.pdf.ocr pages=%s skipped_over_limit=%s",
                            len(ocr.pages), ocr.skipped)
        elif ext == ".docx":
            sections = _docx_sections(Document(BytesIO(content)), images)
        elif ext == ".pptx":
            sections = _pptx_sections(Presentation(BytesIO(content)), images)
        else:
            text = content.decode("utf-8-sig", errors="replace").strip()
            if text:
                sections = _markdown_sections(text) if ext == ".md" else [_section(None, text, None)]
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"Could not parse '{filename}': {exc}") from exc
    if not any(section["text"] for section in sections):
        if ext != ".pdf":
            raise DocumentParseError("No extractable text found.")
        if ocr.unavailable:
            raise DocumentParseError("No extractable text found, and OCR for scanned PDFs is not "
                                     "available on the server (Tesseract is missing or failed).")
        if not ocr.enabled:
            raise DocumentParseError("No extractable text found. Scanned PDFs need OCR, which is "
                                     "turned off on the server (PDF_OCR_ENABLED).")
        raise DocumentParseError("No extractable text found, even with OCR.")
    return sections, images.skipped
