"""Slide-by-slide PDF extraction using PyMuPDF (fitz)."""

from dataclasses import dataclass
import re

import pymupdf


@dataclass(frozen=True)
class ExtractedSlide:
    """Structured representation of a single extracted PDF slide."""

    slide_number: int
    title: str
    text: str
    word_count: int
    has_low_text: bool


_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _clean_text(raw: str) -> str:
    """Normalize horizontal whitespace and excessive blank lines."""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in raw.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def _infer_slide_title(page: pymupdf.Page, cleaned_text: str, slide_number: int) -> str:
    """Infer the slide title using largest font span, falling back to first non-empty line."""
    best_text = ""
    best_size = 0.0

    try:
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(span.get("text", "") for span in spans).strip()
                if not line_text or len(line_text) < 2:
                    continue
                max_span_size = max(float(span.get("size", 0.0)) for span in spans)
                # Prefer the topmost large-font line; break ties by first seen
                if max_span_size > best_size + 0.5 and len(line_text) <= 120:
                    best_size = max_span_size
                    best_text = line_text
    except Exception:
        best_text = ""

    if best_text:
        return _WHITESPACE_RE.sub(" ", best_text).strip()[:100]

    for line in cleaned_text.splitlines():
        candidate = line.strip()
        if candidate:
            return candidate[:100]

    return f"Slide {slide_number}"


def extract_slides_from_pdf(pdf_bytes: bytes) -> list[ExtractedSlide]:
    """Extract slide-level text and inferred titles from a pitch deck PDF.

    Raises:
        ValueError: If the PDF is empty, corrupted, or contains no readable pages.
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF document: {exc}") from exc

    try:
        if doc.page_count == 0:
            raise ValueError("PDF contains zero pages.")

        slides: list[ExtractedSlide] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            slide_number = idx + 1
            raw_text = page.get_text("text") or ""
            cleaned = _clean_text(raw_text)
            title = _infer_slide_title(page, cleaned, slide_number)
            words = cleaned.split()
            word_count = len(words)
            has_low_text = word_count < 8
            slides.append(
                ExtractedSlide(
                    slide_number=slide_number,
                    title=title,
                    text=cleaned if cleaned else f"[Slide {slide_number}: Visual/Image slide with minimal extractable text]",
                    word_count=word_count,
                    has_low_text=has_low_text,
                )
            )
        return slides
    finally:
        doc.close()
