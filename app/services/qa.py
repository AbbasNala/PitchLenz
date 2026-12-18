"""RAG-based investor Q&A service with exact slide-level citations."""

from app.config import Settings
from app.schemas import AskDeckResponse, SlideCitation
from app.services.llm_client import build_llm_client
from app.services.vector_store import FAISSVectorStore, RetrievedChunk


def _clean_excerpt(chunk: RetrievedChunk, max_len: int = 280) -> str:
    prefix = f"[Slide {chunk.slide_number} — {chunk.slide_title}]"
    body = chunk.text.removeprefix(prefix).strip()
    compact = " ".join(body.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def answer_deck_question(
    deck_id: str,
    question: str,
    top_k: int,
    settings: Settings,
    vector_store: FAISSVectorStore,
) -> AskDeckResponse:
    """Retrieve relevant slide chunks from FAISS and generate a cited investor answer."""
    meta = vector_store.get_deck_meta(deck_id)
    deck_mode = meta.get("mode") if settings.llm_mode == "auto" else None
    llm_client = build_llm_client(settings, force_mode=deck_mode)

    query_embedding = llm_client.embed_texts([question], task_type="RETRIEVAL_QUERY")
    retrieved = vector_store.search(deck_id=deck_id, query_embedding=query_embedding, top_k=top_k)

    rag_result = llm_client.answer_question(question=question, retrieved_chunks=retrieved)

    # Build slide-level citations ordered by cited relevance, keeping highest-scoring chunk per slide
    best_by_slide: dict[int, RetrievedChunk] = {}
    for chunk in retrieved:
        existing = best_by_slide.get(chunk.slide_number)
        if existing is None or chunk.score > existing.score:
            best_by_slide[chunk.slide_number] = chunk

    cited_set = set(rag_result.cited_slides)
    ordered_chunks = [c for snum, c in best_by_slide.items() if snum in cited_set]
    if not ordered_chunks:
        ordered_chunks = list(best_by_slide.values())
    ordered_chunks.sort(key=lambda c: c.score, reverse=True)

    citations = [
        SlideCitation(
            slide_number=c.slide_number,
            slide_title=c.slide_title,
            relevance_score=c.score,
            excerpt=_clean_excerpt(c),
        )
        for c in ordered_chunks
    ]

    return AskDeckResponse(
        deck_id=deck_id,
        question=question,
        answer=rag_result.answer,
        confidence=rag_result.confidence,
        mode=llm_client.mode,
        citations=citations,
    )
