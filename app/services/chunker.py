"""Slide-aware text chunking that preserves slide numbers and titles for citation."""

from dataclasses import dataclass

from app.services.pdf_extractor import ExtractedSlide


@dataclass(frozen=True)
class SlideChunk:
    """A single indexable chunk tied to a specific pitch deck slide."""

    chunk_id: str
    slide_number: int
    slide_title: str
    chunk_index: int
    text: str


def chunk_slides(
    slides: list[ExtractedSlide],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[SlideChunk]:
    """Split each slide into overlapping chunks while preserving slide metadata.

    Short slides remain a single chunk so slide-level retrieval stays coherent.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    chunks: list[SlideChunk] = []
    step = chunk_size - chunk_overlap

    for slide in slides:
        header = f"[Slide {slide.slide_number} — {slide.title}]"
        body = slide.text.strip()
        full_text = f"{header}\n{body}" if body else header

        if len(full_text) <= chunk_size:
            chunks.append(
                SlideChunk(
                    chunk_id=f"s{slide.slide_number}_c0",
                    slide_number=slide.slide_number,
                    slide_title=slide.title,
                    chunk_index=0,
                    text=full_text,
                )
            )
            continue

        start = 0
        chunk_idx = 0
        while start < len(body):
            segment = body[start : start + chunk_size].strip()
            if segment:
                chunks.append(
                    SlideChunk(
                        chunk_id=f"s{slide.slide_number}_c{chunk_idx}",
                        slide_number=slide.slide_number,
                        slide_title=slide.title,
                        chunk_index=chunk_idx,
                        text=f"{header}\n{segment}",
                    )
                )
                chunk_idx += 1
            if start + chunk_size >= len(body):
                break
            start += step

    return chunks
