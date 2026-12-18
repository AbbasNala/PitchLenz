"""Orchestrates PDF extraction, chunking, embedding, FAISS indexing, and Founder Scoring."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from app.config import Settings
from app.schemas import DeckAnalysisResponse, SlideSummary
from app.services.chunker import chunk_slides
from app.services.llm_client import BaseLLMClient
from app.services.pdf_extractor import extract_slides_from_pdf
from app.services.vector_store import FAISSVectorStore, sanitize_deck_id


def _build_deck_id(filename: str, requested_deck_id: str | None) -> str:
    if requested_deck_id and requested_deck_id.strip():
        return sanitize_deck_id(requested_deck_id)
    stem = Path(filename or "pitch-deck").stem
    slug = sanitize_deck_id(stem) if any(ch.isalnum() for ch in stem) else "pitch-deck"
    suffix = uuid.uuid4().hex[:6]
    return f"{slug[:60]}-{suffix}"


def analyze_and_index_deck(
    pdf_bytes: bytes,
    filename: str,
    settings: Settings,
    llm_client: BaseLLMClient,
    vector_store: FAISSVectorStore,
    requested_deck_id: str | None = None,
) -> DeckAnalysisResponse:
    """Extract slides from PDF, index chunks in FAISS, and return structured readiness analysis."""
    slides = extract_slides_from_pdf(pdf_bytes)
    chunks = chunk_slides(
        slides,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunk_texts = [c.text for c in chunks]
    embeddings = llm_client.embed_texts(chunk_texts, task_type="RETRIEVAL_DOCUMENT")
    evaluation = llm_client.analyze_deck(slides, filename=filename)

    deck_id = _build_deck_id(filename=filename, requested_deck_id=requested_deck_id)
    slides_summary = [
        SlideSummary(
            slide_number=s.slide_number,
            title=s.title,
            word_count=s.word_count,
            has_low_text=s.has_low_text,
            snippet=s.text.replace("\n", " ")[:180],
        )
        for s in slides
    ]

    response = DeckAnalysisResponse(
        deck_id=deck_id,
        filename=filename,
        total_slides=len(slides),
        indexed_chunks=len(chunks),
        mode=llm_client.mode,
        founder_score=evaluation.founder_score,
        readiness_tier=evaluation.readiness_tier,
        executive_summary=evaluation.executive_summary,
        category_scores=evaluation.category_scores,
        missing_info_flags=evaluation.missing_info_flags,
        key_metrics_extracted=evaluation.key_metrics_extracted,
        slides_summary=slides_summary,
        analyzed_at=datetime.now(timezone.utc).isoformat(),
    )

    vector_store.save_deck(
        deck_id=deck_id,
        chunks=chunks,
        embeddings=embeddings,
        analysis=response,
    )
    return response
