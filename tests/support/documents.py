"""Helpers for uploading documents with images and asking about them."""
from io import BytesIO

import fitz
from PIL import Image

from helpers import chat_body


CHAT = "/api/v1/chat"


def png(width=200, height=150, colour=(200, 30, 30)) -> bytes:
    """A picture with some content (a flat colour block would be filtered as a fill/shadow)."""
    from PIL import ImageDraw

    image = Image.new("RGB", (width, height), colour)
    draw = ImageDraw.Draw(image)
    draw.rectangle((width // 4, height // 4, width * 3 // 4, height * 3 // 4), fill=(20, 20, 20))
    draw.line((0, 0, width, height), fill=(250, 250, 250), width=3)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def flat_png(width=200, height=150, colour=(0, 0, 0), alpha=None) -> bytes:
    """A uniform image, e.g. a drop shadow (black, shape only in the alpha channel)."""
    if alpha is None:
        image = Image.new("RGB", (width, height), colour)
    else:
        image = Image.new("RGBA", (width, height), (*colour, 0))
        mask = Image.linear_gradient("L").resize((width, height)).point(lambda v: v * alpha // 255)
        image.putalpha(mask)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def pdf_with_figure(caption="Figure 1: The Krebs cycle") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "The Krebs cycle releases energy from acetyl-CoA.", fontsize=11)
    page.insert_image(fitz.Rect(72, 100, 272, 250), stream=png())
    page.insert_text((72, 280), caption, fontsize=11)
    page.insert_text((72, 320), "Oxaloacetate is regenerated at the end.", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def upload(client, auth, filename, content, document_id="lec", course_id=1):
    response = client.post(
        "/api/v1/documents/index", headers=auth,
        files={"file": (filename, content, "application/octet-stream")},
        data={"document_id": document_id, "course_id": str(course_id), "owner_id": "10",
              "visibility": "course"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def ask(client, auth, question, **extra):
    response = client.post(CHAT, headers=auth, json=chat_body(question, **extra))
    assert response.status_code == 200, response.text
    return response.json()


def occurrence(ref, offset, data=None, digest=None, caption=None, page=1, page_share=None):
    image = {"ref": ref, "hash": digest or f"h{ref}", "data": data or png(), "offset": offset,
             "caption": caption, "page": page, "method": "embedded"}
    if page_share is not None:
        image["page_share"] = page_share
    return image
