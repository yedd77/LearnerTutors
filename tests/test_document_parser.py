from io import BytesIO

import fitz
import pytest
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from app.services.document_parser import DocumentParseError, extract_sections


def make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx(paragraphs: list[str], table: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)
    if table:
        grid = doc.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                grid.cell(r, c).text = value
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def make_pptx(slides: list[str]) -> bytes:
    presentation = Presentation()
    for text in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        if text:
            box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
            box.text_frame.text = text
    buffer = BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["notes.txt", "notes.md", "NOTES.TXT"])
def test_text_and_markdown(name):
    sections = extract_sections(name, "# Title\n\nHello café".encode("utf-8"))
    expected = {"page": None, "text": "# Title\n\nHello café"}
    if name.lower().endswith(".md"):
        expected["heading"] = "Title"     # Markdown headings are kept for chunk context
    assert sections == [expected]


def test_markdown_comments_in_code_fences_are_not_headings():
    text = ("# Loops\n\nA for loop repeats.\n\n```python\n# compute the mean\nm = sum(xs) / len(xs)\n"
            "```\n\n~~~\n## not a heading either\n~~~\n\n# Functions\n\nA function is reusable.")
    sections = extract_sections("notes.md", text.encode("utf-8"))
    assert [s["heading"] for s in sections] == ["Loops", "Functions"]
    assert "# compute the mean" in sections[0]["text"]
    assert "## not a heading either" in sections[0]["text"]


def test_markdown_fence_closes_only_on_a_matching_bare_marker():
    # "```js" inside an open ```` fence is code; a tilde line does not close a backtick fence.
    text = "````\n```js\n~~~\n# still code\n````\n# Real heading\nbody"
    sections = extract_sections("notes.md", text.encode("utf-8"))
    assert [s.get("heading") for s in sections] == [None, "Real heading"]


def test_utf8_bom_is_removed():
    sections = extract_sections("a.txt", b"\xef\xbb\xbfhello")
    assert sections[0]["text"] == "hello"


def test_pdf_pages_are_numbered_and_blank_pages_skipped():
    sections = extract_sections("a.pdf", make_pdf(["First page text", "", "Third page text"]))
    assert [(s["page"], s["text"]) for s in sections] == [
        (1, "First page text"), (3, "Third page text"),
    ]


def test_pdf_page_limit(configure):
    configure(MAX_PAGES="2")
    with pytest.raises(DocumentParseError, match="2-page limit"):
        extract_sections("a.pdf", make_pdf(["one", "two", "three"]))


def make_pdf_with_margins(bodies: list[str], header: str | None, footer: str | None,
                          title_size: float | None = None) -> bytes:
    """A4 pages with an optional header near the top and "<footer> n" near the bottom."""
    doc = fitz.open()
    for n, body in enumerate(bodies, 1):
        page = doc.new_page(width=595, height=842)
        if header:
            page.insert_text((72, 30), header, fontsize=title_size or 9)
        page.insert_text((72, 300), body, fontsize=11)
        if footer:
            page.insert_text((72, 820), f"{footer} {n}", fontsize=9)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_running_headers_and_footers_are_removed():
    bodies = ["Enzymes lower activation energy.", "Substrates bind the active site.",
              "Inhibitors block enzymes.", "Temperature changes the rate."]
    sections = extract_sections("a.pdf", make_pdf_with_margins(bodies, "BIO101 Dr Lee", "Page"))
    assert [s["text"] for s in sections] == bodies


def test_pdf_margin_lines_are_kept_in_short_documents():
    sections = extract_sections("a.pdf", make_pdf_with_margins(["One.", "Two."], "BIO101", "Page"))
    text = "\n".join(s["text"] for s in sections)
    assert text.count("BIO101") == 2 and "Page 1" in text and "Page 2" in text


def test_pdf_large_repeated_title_at_the_top_is_kept():
    # A slide deck exported to PDF can repeat a heading-sized title on every page.
    bodies = ["Point one about cells.", "Point two about cells.", "Point three about cells."]
    sections = extract_sections("a.pdf", make_pdf_with_margins(bodies, "Cell Biology", None, title_size=20))
    assert all(s["text"].startswith("Cell Biology") for s in sections)
    assert all(s.get("heading") == "Cell Biology" for s in sections)


OCR_MARKER = object()


@pytest.fixture
def fake_ocr(monkeypatch):
    """Stub Tesseract: every OCR'd page reads "Scanned text on page <n>."; records calls."""
    calls = []
    real_get_text = fitz.Page.get_text

    def get_textpage_ocr(self, **kwargs):
        calls.append((self.number + 1, kwargs))
        return OCR_MARKER

    def get_text(self, option="text", *args, textpage=None, **kwargs):
        if textpage is OCR_MARKER:
            span = {"text": f"Scanned text on page {self.number + 1}.", "size": 11.0}
            return {"blocks": [
                {"type": 0, "lines": [{"spans": [span], "bbox": (72, 300, 400, 315)}]},
                {"type": 1, "bbox": (0, 0, 595, 842), "image": b"scan"},
            ]}
        return real_get_text(self, option, *args, textpage=textpage, **kwargs)

    monkeypatch.setattr(fitz.Page, "get_textpage_ocr", get_textpage_ocr)
    monkeypatch.setattr(fitz.Page, "get_text", get_text)
    return calls


def test_scanned_pdf_with_ocr_off_says_so(configure):
    configure(PDF_OCR_ENABLED="false")
    with pytest.raises(DocumentParseError, match="turned off"):
        extract_sections("scan.pdf", make_pdf(["", ""]))


def test_scanned_pages_are_recognised_when_ocr_is_on(configure, fake_ocr):
    configure(PDF_OCR_ENABLED="true", PDF_OCR_LANGUAGE="eng+msa", PDF_OCR_DPI="200")
    sections = extract_sections("scan.pdf", make_pdf(["Typed page.", "", ""]))
    assert [(s["page"], s["text"]) for s in sections] == [
        (1, "Typed page."), (2, "Scanned text on page 2."), (3, "Scanned text on page 3.")]
    # Only pages without a text layer are OCR'd, with the configured language and resolution.
    assert [page for page, _ in fake_ocr] == [2, 3]
    assert fake_ocr[0][1] == {"language": "eng+msa", "dpi": 200, "full": True}
    assert not any(s.get("images") for s in sections)       # the scan itself is not a figure


def test_ocr_stops_at_the_page_cap(configure, fake_ocr):
    configure(PDF_OCR_ENABLED="true", PDF_OCR_MAX_PAGES="1")
    sections = extract_sections("scan.pdf", make_pdf(["", "", ""]))
    assert [s["page"] for s in sections] == [1]
    assert len(fake_ocr) == 1


def test_missing_tesseract_is_reported(configure, monkeypatch):
    configure(PDF_OCR_ENABLED="true")
    calls = []

    def no_tesseract(self, **kwargs):
        calls.append(self.number)
        raise RuntimeError("No tessdata specified and Tesseract is not installed")

    monkeypatch.setattr(fitz.Page, "get_textpage_ocr", no_tesseract)
    with pytest.raises(DocumentParseError, match="not available on the server"):
        extract_sections("scan.pdf", make_pdf(["", "", ""]))
    assert len(calls) == 1                                   # not retried on every page


def test_pdf_title_wrapped_over_several_lines_is_one_heading():
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Chapter 3", fontsize=20)
    page.insert_text((72, 130), "Clinical and Social Perspectives", fontsize=20)
    page.insert_text((72, 160), "on Pharmacy Services", fontsize=20)
    for i, line in enumerate(["Pharmacists support patients in the community.",
                              "Clinical pharmacy focuses on patient care and rational use.",
                              "Services are expanding with prescribing and immunisation."]):
        page.insert_text((72, 220 + 16 * i), line, fontsize=11)
    page.insert_text((72, 300), "Adherence", fontsize=16)
    page.insert_text((72, 330), "Adherence means taking medicines as agreed with the prescriber.", fontsize=11)
    data = doc.tobytes()
    doc.close()

    sections = extract_sections("a.pdf", data)
    assert [s.get("heading") for s in sections] == [
        "Chapter 3 Clinical and Social Perspectives on Pharmacy Services", "Adherence"]
    assert sections[0]["text"].startswith("Chapter 3\nClinical and Social Perspectives\non Pharmacy Services")


def test_pdf_with_no_text_reports_ocr_hint():
    with pytest.raises(DocumentParseError, match="No extractable text"):
        extract_sections("scan.pdf", make_pdf(["", ""]))


def test_docx_paragraphs_and_tables():
    sections = extract_sections(
        "a.docx", make_docx(["Intro paragraph", "Second"], table=[["Term", "Meaning"], ["ATP", "Energy"]]),
    )
    assert [s["page"] for s in sections] == [None, None]
    assert sections[0]["text"] == "Intro paragraph\nSecond"
    assert sections[1]["text"] == "Term | Meaning\nATP | Energy"


def test_docx_tables_stay_in_document_order_under_their_heading():
    doc = Document()
    doc.add_heading("Enzymes", level=1)
    doc.add_paragraph("Enzymes speed up reactions.")
    grid = doc.add_table(rows=2, cols=2)
    for c, value in enumerate(["Enzyme", "Substrate"]):
        grid.cell(0, c).text = value
    for c, value in enumerate(["Amylase", "Starch"]):
        grid.cell(1, c).text = value
    doc.add_heading("Cells", level=1)
    doc.add_paragraph("Cells are the unit of life.")
    buffer = BytesIO()
    doc.save(buffer)

    sections = extract_sections("a.docx", buffer.getvalue())
    assert [(s.get("heading"), s["text"]) for s in sections] == [
        ("Enzymes", "Enzymes\nEnzymes speed up reactions."),
        ("Enzymes", "Enzyme | Substrate\nAmylase | Starch"),
        ("Cells", "Cells\nCells are the unit of life."),
    ]


def test_long_docx_table_repeats_its_header_in_every_group(configure):
    configure(CHUNK_SIZE="200")
    rows = [["Drug", "Target"]] + [[f"drug{i:02d} long name", f"receptor {i:02d}"] for i in range(30)]
    sections = extract_sections("a.docx", make_docx([], table=rows))
    assert len(sections) > 1
    for section in sections:
        assert section["text"].startswith("Drug | Target\n") and len(section["text"]) <= 200
    body = [line for s in sections for line in s["text"].split("\n")[1:]]
    assert body == [f"drug{i:02d} long name | receptor {i:02d}" for i in range(30)]


def test_docx_merged_cells_are_written_once():
    doc = Document()
    grid = doc.add_table(rows=2, cols=3)
    merged = grid.cell(0, 0).merge(grid.cell(0, 1))
    merged.text = "Group"
    grid.cell(0, 2).text = "Value"
    for c, value in enumerate(["a", "b", "c"]):
        grid.cell(1, c).text = value
    buffer = BytesIO()
    doc.save(buffer)
    sections = extract_sections("a.docx", buffer.getvalue())
    assert sections[0]["text"] == "Group | Value\na | b | c"


def test_pptx_slides_are_numbered_and_empty_slides_skipped():
    sections = extract_sections("a.pptx", make_pptx(["Slide one", "", "Slide three"]))
    assert [(s["page"], s["text"]) for s in sections] == [(1, "Slide one"), (3, "Slide three")]


@pytest.mark.parametrize("name,content", [
    ("empty.txt", b""),
    ("blank.txt", b"   \n\t "),
    ("empty.docx", make_docx([])),
])
def test_files_without_text_are_rejected(name, content):
    with pytest.raises(DocumentParseError, match="No extractable text"):
        extract_sections(name, content)


@pytest.mark.parametrize("name", ["virus.exe", "image.png", "noextension", "archive.zip"])
def test_unsupported_extension(name):
    with pytest.raises(DocumentParseError, match="Supported formats"):
        extract_sections(name, b"data")


@pytest.mark.parametrize("name", ["bad.pdf", "bad.docx", "bad.pptx"])
def test_corrupt_files_become_parse_errors(name):
    with pytest.raises(DocumentParseError, match="Could not parse"):
        extract_sections(name, b"this is not a real document")


# --------------------------------------------------------------------------- vector-drawn PDF figures
PLASMA_CAPTION = "FIGURE 1 Plasma concentration versus time"


def _png(width=200, height=150) -> bytes:
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (width, height), (40, 120, 200)).save(buffer, "PNG")
    return buffer.getvalue()


def _draw_chart(page, top=120.0, left=100.0, width=300.0, height=160.0):
    """Axes, a curve and labels: a typical drawn (not embedded) textbook chart."""
    shape = page.new_shape()
    shape.draw_line((left, top + height), (left + width, top + height))       # x axis
    shape.draw_line((left, top), (left, top + height))                        # y axis
    shape.draw_polyline([(left + 10 + i * (width - 20) / 9, top + height - 10 - (i * (9 - i)) * 3.5)
                         for i in range(10)])                                 # curve
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    page.insert_text((left + width / 2 - 10, top + height + 14), "Time", fontsize=8)
    page.insert_text((left - 40, top + 10), "Conc.", fontsize=8)
    return fitz.Rect(left, top, left + width, top + height)


def _page_with(draw) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Drug levels are measured after each dose given to the patient.",
                     fontsize=11)
    draw(page)
    page.insert_text((72, 700), "The concentration then falls as the drug is eliminated from the body.",
                     fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_vector_chart_above_a_figure_caption_is_rendered():
    region = {}

    def draw(page):
        region["chart"] = _draw_chart(page)
        page.insert_text((72, 320), PLASMA_CAPTION, fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    [image] = section["images"]
    assert image["caption"] == PLASMA_CAPTION and image["page"] == 1
    from PIL import Image

    with Image.open(BytesIO(image["data"])) as rendered:
        assert rendered.format == "PNG"
        chart = region["chart"]
        assert rendered.width >= 2 * chart.width and rendered.height >= 2 * chart.height
    # The image sits just before the caption; label text stays in the page text.
    assert section["text"][image["offset"]:].lstrip().startswith(PLASMA_CAPTION)
    assert "Time" in section["text"]


def test_raster_figure_with_the_same_caption_is_not_duplicated():
    def draw(page):
        page.insert_image(fitz.Rect(100, 120, 400, 280), stream=_png())
        page.insert_text((72, 300), PLASMA_CAPTION, fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    [image] = section["images"]
    assert image["caption"] == PLASMA_CAPTION


def test_raster_inside_a_drawn_figure_is_replaced_by_the_rendered_region():
    def draw(page):
        _draw_chart(page)
        page.insert_image(fitz.Rect(150, 140, 300, 250), stream=_png())    # picture inside the axes
        page.insert_text((72, 320), PLASMA_CAPTION, fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    [image] = section["images"]
    from PIL import Image

    with Image.open(BytesIO(image["data"])) as rendered:
        assert rendered.width >= 600                     # the whole chart, not the 150 pt picture


def test_table_rules_are_not_rendered():
    def draw(page):
        shape = page.new_shape()
        for y in (120, 150, 180, 210, 240):
            shape.draw_line((100, y), (400, y))
        for x in (100, 250, 400):
            shape.draw_line((x, 120), (x, 240))
        shape.finish(color=(0, 0, 0), width=0.5)
        shape.commit()
        page.insert_text((72, 260), "TABLE 1 Dosing intervals by drug", fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    assert "images" not in section


def test_page_rules_alone_are_not_a_figure():
    def draw(page):
        shape = page.new_shape()
        shape.draw_line((20, 40), (page.rect.width - 20, 40))          # header rule
        shape.draw_line((20, 800), (page.rect.width - 20, 800))        # footer rule
        shape.finish(color=(0, 0, 0), width=0.5)
        shape.commit()
        page.insert_text((72, 320), "Figure 2 Loading dose and maintenance dose", fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    assert "images" not in section


def test_body_text_paragraph_bounds_the_figure():
    def draw(page):
        shape = page.new_shape()
        shape.draw_line((100, 90), (400, 90))             # an unrelated rule above the paragraph
        shape.draw_line((100, 95), (400, 95))
        shape.finish(color=(0, 0, 0), width=1)
        shape.commit()
        page.insert_text((100, 110), "This is a long body text paragraph line that separates the "
                                     "figure from anything above it.", fontsize=9)
        _draw_chart(page, top=130)
        page.insert_text((72, 330), PLASMA_CAPTION, fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    from PIL import Image

    with Image.open(BytesIO(section["images"][0]["data"])) as rendered:
        assert rendered.height < 2 * (330 - 100)          # did not grow over the paragraph


def test_rendered_figure_is_stored_and_anchored_at_its_caption():
    from app.services import document_images
    from app.services.chunker import chunk_sections

    def draw(page):
        _draw_chart(page)
        page.insert_text((72, 320), PLASMA_CAPTION, fontsize=10)

    sections = extract_sections("a.pdf", _page_with(draw))
    chunks = chunk_sections(sections)
    assert document_images.store_document_images(1, "pk", sections, chunks) == 1
    [entry] = document_images._manifest(1, "pk")
    assert entry["caption"] == PLASMA_CAPTION and entry["page"] == 1
    anchor = chunks[entry["anchor"]] if entry["anchor"] >= 0 else chunks[0]
    assert "Plasma concentration" in anchor["text"] or "Time" in anchor["text"]


def test_short_caption_line_still_renders_the_full_width_figure():
    """A caption line like "FIGURE 3" alone is narrower than its figure."""
    def draw(page):
        page.insert_text((72, 100), "This body paragraph spans the whole text column from the left "
                                    "margin to the right margin.", fontsize=9)
        _draw_chart(page, left=330, width=200)            # chart to the right of the caption
        page.insert_text((72, 320), "FIGURE 3", fontsize=10)

    [section] = extract_sections("a.pdf", _page_with(draw))
    from PIL import Image

    with Image.open(BytesIO(section["images"][0]["data"])) as rendered:
        assert rendered.width >= 2 * 200


def test_rotated_pages_are_not_rendered():
    def draw(page):
        _draw_chart(page)
        page.insert_text((72, 320), PLASMA_CAPTION, fontsize=10)

    doc = fitz.open(stream=_page_with(draw), filetype="pdf")
    doc[0].set_rotation(90)
    [section] = extract_sections("a.pdf", doc.tobytes())
    assert "images" not in section
