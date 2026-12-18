"""Unit tests for PyMuPDF slide extraction and slide-aware chunking."""

from pathlib import Path

import pytest

from app.services.chunker import chunk_slides
from app.services.pdf_extractor import ExtractedSlide, extract_slides_from_pdf


SAMPLE_PDF = Path(__file__).resolve().parent.parent / "sample_data" / "sample_pitch_deck.pdf"


def test_extract_sample_pitch_deck() -> None:
    pdf_bytes = SAMPLE_PDF.read_bytes()
    slides = extract_slides_from_pdf(pdf_bytes)

    assert len(slides) == 10
    assert slides[0].slide_number == 1
    assert "AgroGrid" in slides[0].title
    assert slides[5].slide_number == 6
    assert "Traction" in slides[5].title
    assert "$18,000 MRR" in slides[5].text
    assert all(s.word_count > 10 for s in slides)
    assert all(not s.has_low_text for s in slides)


def test_extract_rejects_empty_and_invalid_pdf() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_slides_from_pdf(b"")

    with pytest.raises(ValueError, match="Failed to parse PDF"):
        extract_slides_from_pdf(b"not-a-valid-pdf-stream")


def test_chunk_slides_preserves_metadata_and_splits_long_slides() -> None:
    long_body = " ".join(f"metric{i}" for i in range(400))
    slides = [
        ExtractedSlide(slide_number=1, title="Cover", text="Short intro text", word_count=3, has_low_text=True),
        ExtractedSlide(slide_number=2, title="Deep Financials", text=long_body, word_count=400, has_low_text=False),
    ]

    chunks = chunk_slides(slides, chunk_size=300, chunk_overlap=50)
    slide1_chunks = [c for c in chunks if c.slide_number == 1]
    slide2_chunks = [c for c in chunks if c.slide_number == 2]

    assert len(slide1_chunks) == 1
    assert "[Slide 1 — Cover]" in slide1_chunks[0].text
    assert len(slide2_chunks) > 2
    assert all(c.slide_title == "Deep Financials" for c in slide2_chunks)
