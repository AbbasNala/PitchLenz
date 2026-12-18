"""Unit tests for the FAISS persistent vector store."""

from pathlib import Path

import pytest

from app.schemas import CategoryScore, CategoryScores, DeckAnalysisResponse, ExtractedMetrics, SlideSummary
from app.services.chunker import SlideChunk
from app.services.llm_client import MockLLMClient
from app.services.vector_store import DeckNotFoundError, FAISSVectorStore, sanitize_deck_id


def _dummy_analysis(deck_id: str) -> DeckAnalysisResponse:
    cat = CategoryScore(score=80, rationale="Solid.", evidence_slides=[1])
    return DeckAnalysisResponse(
        deck_id=deck_id,
        filename="deck.pdf",
        total_slides=2,
        indexed_chunks=2,
        mode="mock",
        founder_score=80,
        readiness_tier="Investor Ready",
        executive_summary="Good deck.",
        category_scores=CategoryScores(
            problem=cat, market=cat, traction=cat, financials=cat, team=cat, moat_gtm=cat
        ),
        missing_info_flags=[],
        key_metrics_extracted=ExtractedMetrics(),
        slides_summary=[
            SlideSummary(slide_number=1, title="Problem", word_count=10, snippet="Problem"),
            SlideSummary(slide_number=2, title="Unit Economics", word_count=10, snippet="CAC LTV"),
        ],
        analyzed_at="2026-12-18T10:00:00+00:00",
    )


def test_faiss_save_search_list_delete(tmp_path: Path) -> None:
    store = FAISSVectorStore(tmp_path)
    llm = MockLLMClient()

    chunks = [
        SlideChunk("s1_c0", 1, "Problem", 0, "[Slide 1 — Problem]\nPost-harvest spoilage causes 32% food waste."),
        SlideChunk("s2_c0", 2, "Unit Economics", 0, "[Slide 2 — Unit Economics]\nCAC is $420 and LTV is $4,800 with 74% margin."),
    ]
    embeddings = llm.embed_texts([c.text for c in chunks])
    store.save_deck("agrogrid", chunks, embeddings, _dummy_analysis("agrogrid"))

    query_emb = llm.embed_texts(["What are CAC and LTV?"])
    results = store.search("agrogrid", query_emb, top_k=2)

    assert len(results) == 2
    assert results[0].slide_number == 2
    assert results[0].score > results[1].score

    listed = store.list_decks()
    assert len(listed) == 1
    assert listed[0].deck_id == "agrogrid"

    store.delete_deck("agrogrid")
    assert store.list_decks() == []

    with pytest.raises(DeckNotFoundError):
        store.search("agrogrid", query_emb, top_k=1)


def test_sanitize_deck_id_prevents_traversal() -> None:
    assert sanitize_deck_id("../My Deck 2026!") == "my-deck-2026"
    with pytest.raises(ValueError):
        sanitize_deck_id("...")
