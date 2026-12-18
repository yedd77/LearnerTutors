"""Draw simple PDF pages and flowcharts for the visual pipeline tests."""
import fitz


def heading_page(doc, heading: str, body: str):
    page = doc.new_page(width=960, height=540)                       # slide-shaped page
    page.insert_text((40, 60), heading, fontsize=28)
    y = 110
    for line in body.split("\n"):
        page.insert_text((40, y), line, fontsize=12)
        y += 18
    return page


def draw_flowchart(page, x=100, y=200):
    """A drawn 3x3 flowchart (no picture object): boxes joined by arrows, about 250x160 pt."""
    for row in range(3):
        for col in range(3):
            left, top = x + col * 90, y + row * 60
            page.draw_rect(fitz.Rect(left, top, left + 70, top + 40), color=(0, 0, 0), fill=(0.2, 0.5, 0.9))
            if col < 2:
                page.draw_line(fitz.Point(left + 70, top + 20), fitz.Point(left + 90, top + 20), color=(0, 0, 0))
            if row < 2:
                page.draw_line(fitz.Point(left + 35, top + 40), fitz.Point(left + 35, top + 60), color=(0, 0, 0))


def tobytes(doc) -> bytes:
    data = doc.tobytes()
    doc.close()
    return data
