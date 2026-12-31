"""Images in course documents: filter, store, describe context, offer as candidates, serve.

Indexing (see app/api/documents.py for the order):

1. document_parser extracts pictures (with transparency masks applied),
   captioned vector figures, and figure_recovery adds figures the vision model
   finds on rendered PDF pages. The chunker anchors each image after a chunk
   (``image_refs``) or before the first chunk (``image_refs_before``).
2. ``stage_images`` filters them (icons, uniform-colour shapes such as drop
   shadows, full-page backgrounds repeated on many pages, duplicates,
   unreadable formats; every skip is recorded with its reason), converts the
   rest to PNG (max 1600 px) and writes them to a staging folder one by one, so
   a document's images are never all held in memory as PNGs. Each entry keeps
   its own page/slide context: heading, ~300 characters of text before and
   after, caption, position on the page and how it was extracted.
3. image_descriptions analyses each staged PNG with the vision model and adds
   the structured result to the entry (kept separate from the context fields).
4. ``commit_images`` writes ``manifest.json`` and swaps the folder in at
   ``storage/document_images/<hash of course+document>/``. The image index
   (vector_store image collection) gets one record per image.

Answering: figure_relevance gathers candidates from the image index and from
``page_candidates`` (images on the same page/section as a retrieved passage),
judges each one, and only approved images get ``IMGn`` markers;
``resolve_markers`` keeps only markers the model may use.

Access: images are course material. Candidates come only from passages or
image records that passed the course/retrieval/visibility filter, and
``image_path`` checks the same filter before a file is served (no public
links). Storage paths never leave this module.
"""
from collections import Counter
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import uuid

from typing import NamedTuple

from PIL import Image, ImageFilter, ImageStat

from app.config import ROOT, get_settings

logger = logging.getLogger(__name__)

IMAGE_ROOT = ROOT / "storage" / "document_images"
MANIFEST_VERSION = 3
MAX_SIDE = 1600                # stored images are scaled down to fit this box
MAX_SOURCE_PIXELS = 40_000_000  # refuse to decode anything larger (decompression bombs)
REPEAT_LIMIT = 3               # an image used this often ...
BACKGROUND_SHARE = 0.6         # ... and covering this much of the page is a slide background
FURNITURE_SHARE = 0.05         # ... or this little, without caption evidence, is page furniture (a logo)
ABSOLUTE_MIN_SIDE = 24         # below this on both sides nothing readable fits, even with a caption
UNIFORM_STDDEV = 2.0           # colour spread below this: a shadow, fill or blank box
EDGE_THUMB = 96                # px: the image is shrunk to this before measuring detail
EDGE_LEVEL = 32                # edge strength (0-255) that counts as a detail pixel

# Skip reasons (diagnostics). The first three depend on size or looks only, locally.
BELOW_MINIMUM_DIMENSIONS = "below_minimum_dimensions"
LIKELY_DECORATIVE_ICON = "likely_decorative_icon"
LOW_INFORMATION_IMAGE = "low_information_image"
DUPLICATE_IMAGE = "duplicate_image"
REPEATED_BACKGROUND = "repeated_background"
UNREADABLE_IMAGE = "unreadable_image"
IMAGE_TOO_LARGE = "image_too_large"
DOCUMENT_IMAGE_LIMIT = "document_image_limit"
DIMENSION_REASONS = frozenset({BELOW_MINIMUM_DIMENSIONS})
HEURISTIC_REASONS = frozenset({LIKELY_DECORATIVE_ICON, LOW_INFORMATION_IMAGE})
MAX_PER_DOCUMENT = 200
MAX_PLACED_PER_ANSWER = 2      # markers kept in the answer; matches Moodle's MAX_FIGURES_PER_ANSWER
CONTEXT_CHARS = 300            # document text kept before and after each image
WIDE_CONTEXT_CHARS = 2000      # page-local text kept each side for progressive vision context

# Retention (see image_descriptions.decide_retention): only "retained" figures are
# indexed, offered as candidates or shown. The others keep their PNG and entry so
# a refresh can retry them; the document itself is never changed.
RETAINED = "retained"
DISCARDED = "discarded"
PENDING = "pending"
FAILED = "failed"
_GENERIC_CAPTION = re.compile(r"^\s*(?:image|picture|figure)?(?:\s+on\s+(?:page|slide)\s+\d+)?\s*$",
                              re.IGNORECASE)
_IMAGE_ID = re.compile(r"^[0-9a-f]{32}$")
_MARKER = re.compile(r"\[(IMG\d+)(?::[^\]\n]*)?\]")


def _folder(course_id: int, document_id: str) -> Path:
    """Per-document folder; hashed so a Moodle document_id can never form a path."""
    digest = hashlib.sha256(f"{int(course_id)}:{document_id}".encode()).hexdigest()[:32]
    return IMAGE_ROOT / digest


def image_id_for(course_id: int, document_id: str, content_hash: str) -> str:
    """Stable image id: the same picture in the same course document always gets the same id."""
    return hashlib.sha256(f"{course_id}:{document_id}:{content_hash}".encode()).hexdigest()[:32]


class Skipped(NamedTuple):
    """An image that is not kept: a reason code (see the constants) and a human detail."""
    reason: str
    detail: str


def edge_share(image: Image.Image) -> float:
    """Share of pixels on a ``EDGE_THUMB`` px thumbnail that sit on a clear edge (0-1).

    A cheap local measure of detail: flat silhouettes and icons have edges only
    at their outline, while charts, equations, diagrams and photos have many.
    """
    flat = image
    if image.mode in ("RGBA", "LA"):
        flat = Image.new("RGB", image.size, "white")
        flat.paste(image, mask=image.getchannel("A"))
    gray = flat.convert("L")
    gray.thumbnail((EDGE_THUMB, EDGE_THUMB))
    edges = gray.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v >= EDGE_LEVEL else 0)
    return edges.histogram()[255] / max(1, gray.width * gray.height)


def screen_image(data: bytes, evidence: bool = False
                 ) -> tuple[bytes, int, int, int, int] | Skipped:
    """``(png, width, height, original_width, original_height)``, or why it is skipped.

    Local checks only, no API call. Size rules come from settings
    (``image_skip_both_below``, ``image_min_side``, ``image_small_side``,
    ``image_max_aspect``, ``image_icon_edge_share``, ``image_low_info_edge_share``):

    - both sides below ``image_skip_both_below``: ``below_minimum_dimensions``;
    - a side below ``image_min_side``: ``likely_decorative_icon`` when the aspect
      ratio is extreme or there is little detail, otherwise kept (a small chart,
      equation or symbol has many edges);
    - smallest side below ``image_small_side``: ``low_information_image`` when it
      is nearly detail-free, otherwise kept;
    - a flat colour or a picture that is blank after transparency (a drop
      shadow, fill or empty box): ``low_information_image``.

    ``evidence`` (a real figure caption or alt text came with the image) protects
    it from every size or detail rule; it is still skipped when unreadable or flat.
    Unreadable formats (e.g. EMF) and decompression bombs are skipped always.
    """
    settings = get_settings()
    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if width * height > MAX_SOURCE_PIXELS:
                return Skipped(IMAGE_TOO_LARGE, f"{width}x{height}")
            short, long = min(width, height), max(width, height)
            if long < ABSOLUTE_MIN_SIDE or (
                    not evidence and long < settings.image_skip_both_below):
                return Skipped(BELOW_MINIMUM_DIMENSIONS,
                               f"{width}x{height}, both sides below {settings.image_skip_both_below}px")
            image.load()
            mode = "RGBA" if image.mode in ("RGBA", "LA", "P", "PA") else "RGB"
            converted = image.convert(mode)
    except Exception as exc:  # Pillow raises many types for unsupported/corrupt data
        return Skipped(UNREADABLE_IMAGE, type(exc).__name__)
    colour = converted.convert("RGB")
    if max(ImageStat.Stat(colour).stddev) < UNIFORM_STDDEV:
        return Skipped(LOW_INFORMATION_IMAGE, "uniform colour (drop shadow, fill or blank)")
    if mode == "RGBA":
        flat = Image.new("RGB", converted.size, "white")
        flat.paste(converted, mask=converted.getchannel("A"))
        if max(ImageStat.Stat(flat).stddev) < UNIFORM_STDDEV:
            return Skipped(LOW_INFORMATION_IMAGE, "blank after transparency")
    if not evidence and short < settings.image_small_side:
        detail = edge_share(converted)
        if short < settings.image_min_side:
            aspect = long / max(1, short)
            if aspect > settings.image_max_aspect:
                return Skipped(LIKELY_DECORATIVE_ICON, f"{width}x{height}, aspect {aspect:.1f}")
            if detail < settings.image_icon_edge_share:
                return Skipped(LIKELY_DECORATIVE_ICON,
                               f"{width}x{height}, little detail ({detail:.3f})")
        elif detail < settings.image_low_info_edge_share:
            return Skipped(LOW_INFORMATION_IMAGE, f"{width}x{height}, little detail ({detail:.3f})")
    converted.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = BytesIO()
    converted.save(buffer, "PNG", optimize=True)
    return buffer.getvalue(), converted.width, converted.height, width, height


def delete_document_images(course_id: int, document_id: str) -> None:
    """Remove every stored image of a document (no error if there are none)."""
    shutil.rmtree(_folder(course_id, document_id), ignore_errors=True)


def delete_course_images(course_id: int, document_ids: set[str] | None = None) -> dict:
    """Remove every stored image folder of a course; return ``images`` and ``document_ids``.

    Folder names are hashes, so folders are found through their manifest's
    ``course_id``. Folders of the given ``document_ids`` are removed too (with their
    staging folders), in case a manifest is missing or unreadable. Other courses'
    folders are never touched: a folder is removed only when its manifest names
    this course or its name is this course's hash of a known document id.
    """
    images, found_ids = 0, set()
    if not IMAGE_ROOT.is_dir():
        return {"images": 0, "document_ids": found_ids}
    known = {_folder(course_id, document_id).name: str(document_id) for document_id in document_ids or ()}
    for folder in [p for p in IMAGE_ROOT.iterdir() if p.is_dir()]:
        owner = known.get(folder.name.split(".")[0])
        if owner is None:
            try:
                data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or data.get("course_id") != int(course_id):
                continue
            owner = str(data.get("document_id") or "")
        images += sum(1 for path in folder.glob("*.png"))
        shutil.rmtree(folder, ignore_errors=True)
        if owner:
            found_ids.add(owner)
    return {"images": images, "document_ids": found_ids}


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def _contexts(sections: list[dict]) -> dict[int, dict]:
    """Page-local context of every image occurrence, by ref: heading and nearby text.

    ``context_before``/``context_after`` keep up to ``WIDE_CONTEXT_CHARS`` of the
    same section's text in document order, line breaks included, for progressive
    vision context (image_descriptions.context_for). A section is one page or
    slide, so the wider context never crosses into another page or section.
    """
    contexts: dict[int, dict] = {}
    for section in sections:
        text = section.get("text") or ""
        for image in section.get("images") or []:
            offset = max(0, min(int(image.get("offset", 0)), len(text)))
            contexts[image["ref"]] = {
                "heading": section.get("heading"),
                "text_before": _clean(text[max(0, offset - CONTEXT_CHARS):offset]),
                "text_after": _clean(text[offset:offset + CONTEXT_CHARS]),
                "context_before": text[max(0, offset - WIDE_CONTEXT_CHARS):offset].strip(),
                "context_after": text[offset:offset + WIDE_CONTEXT_CHARS].strip(),
            }
    return contexts


def has_genuine_caption(entry: dict) -> bool:
    """A real figure caption or alt text, not a fallback label ("image on page 4", a slide title)."""
    if "has_caption" in entry:
        return bool(entry["has_caption"])
    caption = str(entry.get("caption") or "")
    return bool(caption.strip()) and not _GENERIC_CAPTION.match(caption)


def retention_of(entry: dict) -> str:
    """The entry's retention status.

    Entries from before retention existed: a successful non-decorative analysis
    with a description, or a genuine caption, counts as retained; an uncaptioned
    image without an analysis is pending (failed after a failed analysis) until
    a refresh analyses it. Never retained on its page number alone.
    """
    if entry.get("retention"):
        return entry["retention"]
    if entry.get("vision_status") == "ok":
        if entry.get("classification") == "decorative":
            return DISCARDED
        return RETAINED if entry.get("description") or has_genuine_caption(entry) else DISCARDED
    if has_genuine_caption(entry):
        return RETAINED
    return FAILED if entry.get("vision_status") == "failed" else PENDING


def usable(entry: dict) -> bool:
    """May this figure be indexed, offered as a candidate and shown in an answer?"""
    return retention_of(entry) == RETAINED


class StagedImages:
    """A document's filtered images written to a staging folder, not yet visible."""

    def __init__(self, course_id: int, document_id: str):
        self.course_id = int(course_id)
        self.document_id = str(document_id)
        self.folder = _folder(course_id, document_id)
        self.staging = self.folder.with_name(f"{self.folder.name}.{uuid.uuid4().hex}.tmp")
        self.entries: list[dict] = []
        self.skipped: list[dict] = []
        self.metrics: dict[str, int] = {}

    def png(self, image_id: str) -> bytes:
        """The staged PNG of one image (read on demand, never all at once)."""
        return (self.staging / f"{image_id}.png").read_bytes()


def skip_metrics(entries: list[dict], skipped: list[dict]) -> dict[str, int]:
    """Counts for the diagnostics: images found, kept, and skipped by kind (occurrences, not rows)."""
    counts = Counter()
    for row in skipped:
        counts[row.get("reason", "")] += int(row.get("count", 1))
    dimension = sum(counts[r] for r in DIMENSION_REASONS)
    heuristic = sum(counts[r] for r in HEURISTIC_REASONS | {REPEATED_BACKGROUND})
    duplicates = counts[DUPLICATE_IMAGE]
    other = sum(counts.values()) - dimension - heuristic - duplicates
    return {"discovered": len(entries) + sum(counts.values()), "kept": len(entries),
            "skipped_dimension": dimension, "skipped_heuristic": heuristic,
            "duplicates": duplicates, "skipped_other": other}


def stage_images(course_id: int, document_id: str, sections: list[dict], chunks: list[dict],
                 skipped: list[dict] | None = None) -> StagedImages:
    """Filter and convert the anchored images into a staging folder, in reading order.

    Entry fields: ``image_id``, ``content_hash`` (of the picture's bytes; same
    picture, same hash, in any document), ``anchor`` (chunk index the image
    follows; -1 = before the first chunk), ``page``, ``bbox`` (points),
    ``page_share``, ``method``, ``caption``, ``heading``, ``text_before``,
    ``text_after``, ``width``/``height`` (stored PNG),
    ``original_width``/``original_height``.

    ``skipped`` (e.g. from the parser) is extended with one row per distinct
    picture that is not kept: ``reason`` (a code, see the constants), ``detail``,
    ``page``, ``method`` and ``count`` (how many times it occurs). The same
    picture again is a ``duplicate_image`` row, not another image. A picture
    repeated on ``REPEAT_LIMIT`` or more pages without caption evidence is
    page furniture (a background or a small logo) and is skipped; one repeated
    figure with a real caption is kept once. Whether a kept image is
    decorative is for the vision model to decide.
    """
    staged = StagedImages(course_id, document_id)
    staged.skipped = [dict(row) for row in skipped or []]
    occurrences = {image["ref"]: image for section in sections for image in section.get("images") or []}
    contexts = _contexts(sections)
    uses = Counter(image["hash"] for image in occurrences.values())
    evidence_hits = Counter(image["hash"] for image in occurrences.values() if image.get("caption_evidence"))
    anchored: list[tuple[int, int]] = []          # (anchor, ref) in reading order
    for chunk in chunks:
        anchored += [(-1, ref) for ref in chunk.get("image_refs_before", [])]
        anchored += [(chunk["chunk_index"], ref) for ref in chunk.get("image_refs", [])]

    kept: dict[str, str] = {}                     # content hash -> image id kept
    rejected: dict[str, dict] = {}                # content hash -> its skip row
    duplicates: dict[str, dict] = {}              # content hash -> its duplicate row
    for anchor, ref in anchored:
        image = occurrences.get(ref)
        if image is None:
            continue
        digest = image["hash"]
        base = {"page": image.get("page"), "method": image.get("method", "embedded"),
                "hash": digest[:12], "count": 1}
        if digest in rejected:
            rejected[digest]["count"] += 1        # same picture, same outcome
            continue
        if digest in kept:
            row = duplicates.get(digest)
            if row is None:
                row = duplicates[digest] = {**base, "reason": DUPLICATE_IMAGE, "count": 0,
                                            "detail": "same picture as a kept image", "of": kept[digest]}
                staged.skipped.append(row)
            row["count"] += 1
            continue

        # A repeated picture needs caption evidence on half of its occurrences (one stray
        # "Graph ..." line near a slide background must not make the background a figure).
        has_evidence = evidence_hits[digest] > 0 if uses[digest] < REPEAT_LIMIT             else evidence_hits[digest] * 2 >= uses[digest]
        share = image.get("page_share")
        background = share is not None and share >= BACKGROUND_SHARE        # covers the page: never a figure
        verdict: Skipped | tuple
        if uses[digest] >= REPEAT_LIMIT and (background or (
                not has_evidence and (share is None or share <= FURNITURE_SHARE))):
            verdict = Skipped(REPEATED_BACKGROUND if background else LIKELY_DECORATIVE_ICON,
                              f"repeated on {uses[digest]} pages")
        elif len(staged.entries) >= MAX_PER_DOCUMENT:
            verdict = Skipped(DOCUMENT_IMAGE_LIMIT, f"more than {MAX_PER_DOCUMENT} images")
        elif "data" not in image:
            verdict = Skipped(UNREADABLE_IMAGE, "no image data")
        else:
            verdict = screen_image(image["data"], evidence=has_evidence)
        if isinstance(verdict, Skipped):
            row = {**base, "reason": verdict.reason, "detail": verdict.detail}
            rejected[digest] = row
            staged.skipped.append(row)
            continue

        png, width, height, original_width, original_height = verdict
        image_id = image_id_for(course_id, document_id, digest)
        kept[digest] = image_id
        staged.staging.mkdir(parents=True, exist_ok=True)
        (staged.staging / f"{image_id}.png").write_bytes(png)
        context = contexts.get(ref, {})
        entry = {
            "image_id": image_id, "content_hash": digest[:32], "anchor": anchor,
            "page": image.get("page"), "method": image.get("method", "embedded"),
            "caption": image.get("caption"),
            "has_caption": bool(image.get("caption_evidence") and image.get("caption")),
            "heading": context.get("heading"), "text_before": context.get("text_before", ""),
            "text_after": context.get("text_after", ""),
            "context_before": context.get("context_before", ""),
            "context_after": context.get("context_after", ""),
            "width": width, "height": height,
            "original_width": original_width, "original_height": original_height,
        }
        if image.get("bbox"):
            entry["bbox"] = image["bbox"]
        if share is not None:
            entry["page_share"] = share
        if uses[digest] > 1:
            entry["occurrences"] = uses[digest]
        staged.entries.append(entry)
    staged.metrics = skip_metrics(staged.entries, staged.skipped)
    return staged


def _manifest_payload(course_id: int, document_id: str, entries: list[dict],
                      skipped: list[dict], metrics: dict | None = None,
                      refresh: dict | None = None) -> str:
    data = {"version": MANIFEST_VERSION, "course_id": int(course_id),
            "document_id": str(document_id), "images": entries, "skipped": skipped,
            "metrics": metrics or {}}
    if refresh:
        data["refresh"] = refresh
    return json.dumps(data)


def commit_images(staged: StagedImages) -> int:
    """Make the staged images the document's images (replacing older ones); return the count."""
    try:
        delete_document_images(staged.course_id, staged.document_id)
        if staged.entries or staged.skipped:
            staged.staging.mkdir(parents=True, exist_ok=True)
            (staged.staging / "manifest.json").write_text(
                _manifest_payload(staged.course_id, staged.document_id, staged.entries, staged.skipped,
                                  staged.metrics),
                encoding="utf-8")
            os.replace(staged.staging, staged.folder)
    finally:
        shutil.rmtree(staged.staging, ignore_errors=True)
    return len(staged.entries)


def discard_images(staged: StagedImages | None) -> None:
    """Remove a staging folder that will not be committed."""
    if staged is not None:
        shutil.rmtree(staged.staging, ignore_errors=True)


def store_document_images(course_id: int, document_id: str, sections: list[dict],
                          chunks: list[dict]) -> int:
    """Stage and commit in one step (no vision analysis); return the count stored."""
    return commit_images(stage_images(course_id, document_id, sections, chunks))


def read_manifest(course_id: int, document_id: str) -> dict | None:
    """The document's manifest, or None (missing, unreadable or another course's)."""
    path = _folder(course_id, document_id) / "manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("course_id") != int(course_id) or data.get("document_id") != str(document_id):
        return None
    return data


def _manifest(course_id: int, document_id: str) -> list[dict]:
    """The document's image entries (empty when there are none)."""
    data = read_manifest(course_id, document_id)
    return data.get("images", []) if data else []


def update_manifest(course_id: int, document_id: str, entries: list[dict],
                    refresh: dict | None = None) -> None:
    """Replace the image entries of an existing manifest atomically (images unchanged).

    ``refresh`` (counts of the latest refresh run) is stored for the diagnostics.
    """
    data = read_manifest(course_id, document_id)
    if data is None:
        return
    path = _folder(course_id, document_id) / "manifest.json"
    temporary = path.with_name(f"manifest.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            _manifest_payload(course_id, document_id, entries, data.get("skipped", []),
                              data.get("metrics"), refresh or data.get("refresh")),
            encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def stored_png(course_id: int, document_id: str, image_id: str) -> bytes | None:
    """The stored PNG of a manifest image (for vision calls), or None."""
    if not _IMAGE_ID.match(image_id or ""):
        return None
    path = _folder(course_id, document_id) / f"{image_id}.png"
    try:
        return path.read_bytes()
    except OSError:
        return None


def entry_for(course_id: int, document_id: str, image_id: str) -> dict | None:
    """One manifest entry by id."""
    return next((e for e in _manifest(course_id, document_id) if e.get("image_id") == image_id), None)


def label(entry: dict) -> str:
    """Short label for an image (genuine caption, else the vision-generated caption, else
    the description): document text, so brackets/newlines are removed."""
    caption = entry.get("caption") if has_genuine_caption(entry) else ""
    text = re.sub(r"[\[\]\n\r]+", " ", caption or entry.get("generated_caption")
                  or entry.get("description") or entry.get("caption") or "").strip()
    if text:
        return text[:200]
    return f"image on page {entry['page']}" if entry.get("page") else "image"


_caption = label                     # older name, kept for callers and tests


def page_candidates(passages: list[dict], course_id: int) -> list[dict]:
    """Images on the same page/section as the retrieved passages.

    A passage covering chunks i..j (``chunk_range``) offers the images anchored
    inside it (i..j; images before the first chunk count for chunk 0). When the
    image and the passage both have a heading they must match, so a figure from
    the previous or next slide/section never rides along. Passages without
    ``chunk_range`` (legacy chunks) offer nothing. Each image is offered once.
    """
    candidates: list[dict] = []
    seen: set[str] = set()
    for position, passage in enumerate(passages):
        span = passage.get("chunk_range")
        if not span:
            continue
        start, end = span
        metadata = passage.get("metadata", {})
        document_id = str(metadata.get("document_id", ""))
        heading = str(metadata.get("heading") or "")
        for entry in _manifest(course_id, document_id):
            if not usable(entry):
                continue                  # discarded, pending or failed: never offered
            anchor = entry.get("anchor", -2)
            inside = start <= anchor <= end or (anchor == -1 and start == 0)
            if not inside or entry["image_id"] in seen:
                continue
            if heading and entry.get("heading") and entry["heading"] != heading:
                continue
            seen.add(entry["image_id"])
            candidates.append({"image_id": entry["image_id"], "document_id": document_id,
                               "filename": str(metadata.get("filename", "")), "entry": entry,
                               "passage": position})
    return candidates


_KEPT_MARKER = re.compile(r"\[IMG\d+\]")
# What models put between a marker and its caption: "[IMG1]: ...", "[IMG1] - ...".
_MARKER_LEAD = re.compile(r"^[\s:\-\u2013\u2014.,;]+")


def _markers_on_own_lines(answer: str) -> str:
    """Move every ``[IMGn]`` that shares a line with text onto its own line.

    The frontend only turns a line holding nothing but ``[IMGn]`` into a figure,
    so ``[IMG1]: This figure shows ...`` would render as text. A marker leading
    its line goes before the remaining text; one inside a sentence goes after it.
    """
    out: list[str] = []
    for line in answer.split("\n"):
        markers = _KEPT_MARKER.findall(line)
        if not markers or line.strip() in markers and len(markers) == 1:
            out.append(line)
            continue
        leading = line.lstrip().startswith(markers[0])
        text = re.sub(r"[ \t]{2,}", " ", _KEPT_MARKER.sub(" ", line)).strip()
        if leading:
            text = _MARKER_LEAD.sub("", text)
        figures = "\n\n".join(markers)
        if not text:
            out.append(figures)
        else:
            out.append(f"{figures}\n\n{text}" if leading else f"{text}\n\n{figures}")
    return "\n".join(out)


_CAPTION_NUMBER = re.compile(r"\b(?:fig(?:ure)?\.?)\s*(\d+(?:\.\d+)*)", re.IGNORECASE)
# "[Fig. 29.1B]", "[Figure 3]: ...", "[Fig 2.4 (A)]": a figure cited by its document number.
_CITED_FIGURE = re.compile(r"\[\s*fig(?:ure)?\.?\s*(\d+(?:\.\d+)*)[A-Za-z]?\b[^\]\n]*\]", re.IGNORECASE)


def _figure_numbers_to_markers(answer: str, images: list[dict]) -> str:
    """Turn ``[Fig. 29.1B]`` into ``[IMGn]`` when exactly one supplied figure has that caption number.

    Models sometimes cite a listed figure by the number in its caption instead
    of its marker; the figure would then silently not be shown. Only figures
    supplied for this answer can match, so nothing new becomes reachable.
    """
    by_number: dict[str, list[str]] = {}
    for image in images:
        found = _CAPTION_NUMBER.search(str(image.get("caption") or ""))
        if found:
            by_number.setdefault(found.group(1), []).append(image["marker"])

    def replace(match: re.Match) -> str:
        markers = by_number.get(match.group(1), [])
        return f"[{markers[0]}]" if len(markers) == 1 else match.group(0)

    return _CITED_FIGURE.sub(replace, answer) if by_number else answer


# A heading line that only announces a figure: "Figure:", "**Figures**", "### Figure", "Figure 1:".
_FIGURE_HEADING = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*figures?(?:[ \t]+\d+(?:\.\d+)*)?"
                             r"[ \t]*:?[ \t]*(?:\*\*|__)?[ \t]*:?[ \t]*$", re.IGNORECASE)
# A paragraph or list item that describes a figure: "This figure illustrates ...",
# "- [Fig. 29.1B]: This figure shows ...", "The diagram shows ...".
_FIGURE_DESCRIPTION = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?(?:\[[^\]\n]*\][ \t]*:?[ \t]*)?"
    r"(?:this|the|above|below)[ \t]+(?:figure|diagram|image|illustration|picture)\b"
    r"[^\n]*\b(?:illustrates|shows|depicts|presents|represents|displays)\b", re.IGNORECASE)
# A figure label with its description on the same line: "Figure : This diagram ...",
# "**Figure**: ...", "**Figure 2:** ...", "- Fig. 3 – ...", "Diagram: ...".
_FIGURE_LABEL_LINE = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?(?:#{1,6}[ \t]*)?(?:\*\*|__|\*|_)?[ \t]*"
    r"(?:figures?|fig\.?|diagram|image|illustration)(?:[ \t]+\d[\w.]*(?:[ \t]*\([A-Za-z]\))?)?"
    r"[ \t]*(?:\*\*|__|\*|_)?[ \t]*[:–—][ \t]*(?:\*\*|__|\*|_)?[ \t]*\S", re.IGNORECASE)


def _drop_unshown_figure_sections(answer: str) -> str:
    """Remove a "Figure:" section describing a figure when no figure is shown.

    With no figure placed, the student would read a description of a picture that
    is not there. Only a figure heading and the paragraphs directly under it that
    describe a figure are removed, plus stand-alone "This figure shows ..."
    paragraphs and lines that put a figure label and its description on one
    line ("Figure : This diagram illustrates ..."); the rest of the answer is
    unchanged.
    """
    blocks = re.split(r"\n[ \t]*\n", answer)
    kept: list[str] = []
    after_heading = False
    for block in blocks:
        lines = [line for line in block.split("\n") if line.strip()]
        if lines and _FIGURE_HEADING.match(lines[0]):
            rest = lines[1:]
            if not rest or all(_FIGURE_DESCRIPTION.match(line) for line in rest):
                after_heading = True
                continue
        if lines and all(_FIGURE_DESCRIPTION.match(line) for line in lines):
            after_heading = False
            continue
        after_heading = False
        remaining = [line for line in block.split("\n") if not _FIGURE_LABEL_LINE.match(line)]
        if any(line.strip() for line in remaining):
            kept.append("\n".join(remaining))
    return "\n\n".join(kept)


def resolve_markers(answer: str, images: list[dict], limit: int = MAX_PLACED_PER_ANSWER,
                    stats: dict | None = None) -> tuple[str, list[dict]]:
    """Normalise ``[IMGn: ...]`` to ``[IMGn]``, drop markers that were not supplied or repeat.

    Only the first ``limit`` distinct supplied markers (in answer order) are
    kept; later ones are dropped like unknown ones. A dropped marker alone on
    its line takes the line with it. If ``stats`` is given, its ``over_limit``
    is set to the number of distinct markers dropped for the limit.
    Returns the cleaned answer and the images with ``placed`` set.
    """
    known = {image["marker"] for image in images}
    placed: list[str] = []
    over_limit: set[str] = set()
    dropped = "\x00"                      # placeholder so lone-marker lines can be removed whole

    def replace(match: re.Match) -> str:
        marker = match.group(1)
        if marker not in known or marker in placed:
            return dropped
        if len(placed) >= limit:
            over_limit.add(marker)
            return dropped
        placed.append(marker)
        return f"[{marker}]"

    cleaned = _MARKER.sub(replace, _figure_numbers_to_markers(answer, images))
    cleaned = re.sub(rf"^[ \t]*(?:{dropped}[ \t]*)+(?:\n|$)", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace(dropped, "")
    cleaned = _markers_on_own_lines(cleaned)
    if not placed:
        cleaned = _drop_unshown_figure_sections(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if stats is not None:
        stats["over_limit"] = len(over_limit)
    return cleaned, [{**image, "placed": image["marker"] in placed} for image in images]


def image_path(image_id: str, course_id: int, document_id: str, document_visible) -> Path | None:
    """The stored file if the image belongs to this course document and it is searchable.

    ``document_visible(course_id, document_id)`` must apply the vector store's
    course/retrieval/visibility filter, so deleted or disabled documents fail.
    """
    if not _IMAGE_ID.match(image_id or ""):
        return None
    if not any(entry["image_id"] == image_id for entry in _manifest(course_id, document_id)):
        return None
    if not document_visible(course_id, document_id):
        return None
    path = _folder(course_id, document_id) / f"{image_id}.png"
    return path if path.is_file() else None


_DIAGNOSTIC_FIELDS = (
    "image_id", "page", "method", "bbox", "page_share", "anchor", "width", "height",
    "original_width", "original_height", "occurrences", "caption", "heading", "text_before",
    "text_after", "vision_status", "vision_error", "vision_error_code", "vision", "description", "interpretation",
    "image_type", "main_subject", "visible_text", "relationships", "educational_purpose",
    "classification", "confidence", "indexed", "content_hash", "vision_source",
    "generated_caption", "elements", "context_used", "sufficient_context", "readable",
    "context_level", "vision_context", "vision_calls", "retention_basis", "discard_reason",
)


def diagnostics(course_id: int, document_id: str) -> dict | None:
    """What was stored and skipped for one document, and why (no storage paths)."""
    data = read_manifest(course_id, document_id)
    if data is None:
        return None
    images = []
    for entry in data.get("images", []):
        row = {key: entry[key] for key in _DIAGNOSTIC_FIELDS if key in entry}
        row["has_caption"] = has_genuine_caption(entry)
        row["vision_performed"] = int(entry.get("vision_calls") or 0) > 0 or entry.get("vision_status") == "ok"
        row["retention"] = retention_of(entry)
        images.append(row)
    retention = Counter(row["retention"] for row in images)
    statuses = Counter(entry.get("vision_status", "not_analysed") for entry in images)
    classes = Counter(entry.get("classification", "unknown") for entry in images)
    skipped = data.get("skipped", [])
    reasons = Counter()
    for row in skipped:
        reasons[row.get("reason", "")] += int(row.get("count", 1))
    return {
        "course_id": int(course_id), "document_id": str(document_id),
        "manifest_version": data.get("version", 1),
        "stored": len(images), "skipped_count": sum(reasons.values()),
        "skipped_by_reason": dict(reasons),
        "metrics": data.get("metrics", {}), "refresh": data.get("refresh"),
        "vision_status": dict(statuses), "classification": dict(classes),
        "retention": dict(retention),
        "vision_calls": sum(int(row.get("vision_calls") or 0) for row in images),
        "images": images, "skipped": skipped,
    }


def course_analyses(course_id: int, exclude_document: str) -> dict[str, dict]:
    """Successful vision analyses of the course's other documents, by picture content hash.

    Lets an identical picture (a lecture-series crest, a figure reused in several
    decks) be analysed once per course instead of once per document. Only this
    course's manifests are read, so nothing crosses courses.
    """
    found: dict[str, dict] = {}
    try:
        folders = [p for p in IMAGE_ROOT.iterdir() if p.is_dir() and not p.name.endswith(".tmp")]
    except OSError:
        return found
    for folder in folders:
        try:
            data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("course_id") != int(course_id) or data.get("document_id") == str(exclude_document):
            continue
        for entry in data.get("images", []):
            if entry.get("content_hash") and entry.get("vision_status") == "ok":
                found.setdefault(entry["content_hash"], entry)
    return found
