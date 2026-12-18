"""Unit tests verifying GeminiLLMClient request construction and response parsing."""

from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.services.llm_client import GeminiLLMClient, build_llm_client
from app.services.pdf_extractor import ExtractedSlide
from app.services.vector_store import RetrievedChunk


def test_build_llm_client_auto_resolution() -> None:
    mock_cfg = Settings(llm_mode="auto", gemini_api_key="")
    assert build_llm_client(mock_cfg).mode == "mock"

    placeholder_cfg = Settings(llm_mode="auto", gemini_api_key="your_api_key_here")
    assert build_llm_client(placeholder_cfg).mode == "mock"


def test_gemini_client_embed_analyze_and_qa(monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []

    class FakeModels:
        def embed_content(self, **kwargs):
            calls.append(("embed_content", kwargs))
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.6, 0.8, 0.0]),
                    SimpleNamespace(values=[0.0, 1.0, 0.0]),
                ]
            )

        def generate_content(self, **kwargs):
            calls.append(("generate_content", kwargs))
            schema = kwargs["config"].response_schema
            if schema.__name__ == "StructuredDeckEvaluation":
                payload = (
                    '{"founder_score": 84, "readiness_tier": "Investor Ready", '
                    '"executive_summary": "Strong traction and unit economics.", '
                    '"category_scores": {'
                    '"problem": {"score": 85, "rationale": "Clear pain", "evidence_slides": [2]},'
                    '"market": {"score": 82, "rationale": "Bottom-up TAM", "evidence_slides": [4]},'
                    '"traction": {"score": 88, "rationale": "$18K MRR", "evidence_slides": [6]},'
                    '"financials": {"score": 80, "rationale": "11.4x LTV:CAC", "evidence_slides": [8]},'
                    '"team": {"score": 85, "rationale": "Ex-Ninjacart & IITR", "evidence_slides": [9]},'
                    '"moat_gtm": {"score": 80, "rationale": "FPO network", "evidence_slides": [5]}'
                    '}, '
                    '"missing_info_flags": [], '
                    '"key_metrics_extracted": {"tam_sam_som": "$48B TAM", "revenue_or_arr": "$18K MRR"}}'
                )
            else:
                payload = (
                    '{"answer": "CAC is $420 and LTV is $4,800 (Slide 8).", '
                    '"cited_slides": [8], "confidence": "high"}'
                )
            return SimpleNamespace(text=payload)

    fake_genai_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr("app.services.llm_client.genai.Client", lambda api_key: fake_genai_client)

    cfg = Settings(llm_mode="gemini", gemini_api_key="test-key-123")
    client = GeminiLLMClient(cfg)

    vecs = client.embed_texts(["slide 1", "slide 2"])
    assert vecs.shape == (2, 3)
    assert np.allclose(vecs[0], [0.6, 0.8, 0.0], atol=1e-6)

    slides = [ExtractedSlide(slide_number=1, title="Cover", text="AgroGrid", word_count=1, has_low_text=True)]
    evaluation = client.analyze_deck(slides, "deck.pdf")
    assert evaluation.founder_score == 84
    assert evaluation.category_scores.traction.evidence_slides == [6]

    rag = client.answer_question(
        "What is CAC?",
        [RetrievedChunk("s8_c0", 8, "Unit Economics", "CAC $420 / LTV $4,800", 0.92)],
    )
    assert rag.cited_slides == [8]
    assert rag.confidence == "high"
    assert len(calls) == 3
