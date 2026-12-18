"""Pydantic request and response schemas for PitchLenz."""

from typing import Literal

from pydantic import BaseModel, Field


class CategoryScore(BaseModel):
    """Score and slide-backed rationale for a single pitch deck dimension."""

    score: int = Field(..., ge=0, le=100, description="Dimension score from 0 to 100")
    rationale: str = Field(..., description="Concise justification grounded in the deck")
    evidence_slides: list[int] = Field(
        default_factory=list,
        description="1-based slide numbers supporting this score",
    )


class CategoryScores(BaseModel):
    """Breakdown of Founder/Readiness Score across core investor dimensions."""

    problem: CategoryScore
    market: CategoryScore
    traction: CategoryScore
    financials: CategoryScore
    team: CategoryScore
    moat_gtm: CategoryScore


class MissingInfoFlag(BaseModel):
    """Actionable gap or red flag detected during pitch deck review."""

    category: str = Field(..., description="Affected evaluation area (e.g., Financials)")
    severity: Literal["high", "medium", "low"]
    issue: str = Field(..., description="Specific missing or weak information")
    recommendation: str = Field(..., description="Concrete fix for the founder")


class ExtractedMetrics(BaseModel):
    """Key financial and traction metrics extracted from the deck."""

    tam_sam_som: str | None = None
    revenue_or_arr: str | None = None
    growth_rate: str | None = None
    cac_ltv: str | None = None
    burn_and_runway: str | None = None
    funding_ask: str | None = None


class SlideSummary(BaseModel):
    """Extracted metadata and preview for an individual slide."""

    slide_number: int = Field(..., ge=1)
    title: str
    word_count: int = Field(..., ge=0)
    has_low_text: bool = False
    snippet: str


class DeckAnalysisResponse(BaseModel):
    """Structured Founder Score and document extraction report for a pitch deck."""

    deck_id: str
    filename: str
    total_slides: int = Field(..., ge=1)
    indexed_chunks: int = Field(..., ge=1)
    mode: Literal["gemini", "mock"]
    founder_score: int = Field(..., ge=0, le=100)
    readiness_tier: str
    executive_summary: str
    category_scores: CategoryScores
    missing_info_flags: list[MissingInfoFlag] = Field(default_factory=list)
    key_metrics_extracted: ExtractedMetrics
    slides_summary: list[SlideSummary]
    analyzed_at: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "deck_id": "agrogrid-seed-2026",
                "filename": "sample_pitch_deck.pdf",
                "total_slides": 10,
                "indexed_chunks": 10,
                "mode": "gemini",
                "founder_score": 82,
                "readiness_tier": "Investor Ready",
                "executive_summary": (
                    "Strong B2B agri-supply chain deck with verified pilot traction ($18K MRR, "
                    "22% MoM growth) and clear $750K seed ask, with minor gaps in cohort retention."
                ),
                "category_scores": {
                    "problem": {"score": 88, "rationale": "Clear pain point quantified.", "evidence_slides": [2]},
                    "market": {"score": 84, "rationale": "Bottom-up SAM/SOM defined.", "evidence_slides": [4]},
                    "traction": {"score": 85, "rationale": "$18K MRR across 42 FPOs.", "evidence_slides": [6]},
                    "financials": {"score": 78, "rationale": "CAC/LTV stated; 18-mo runway.", "evidence_slides": [8, 10]},
                    "team": {"score": 82, "rationale": "Domain + tech founders.", "evidence_slides": [9]},
                    "moat_gtm": {"score": 76, "rationale": "Regional mandi partnerships.", "evidence_slides": [5, 7]},
                },
                "missing_info_flags": [
                    {
                        "category": "Traction",
                        "severity": "medium",
                        "issue": "Net revenue retention / 6-month buyer churn not specified.",
                        "recommendation": "Add cohort retention metrics on Slide 6.",
                    }
                ],
                "key_metrics_extracted": {
                    "tam_sam_som": "$48B TAM / $6.2B SAM / $320M SOM",
                    "revenue_or_arr": "$18K MRR ($216K ARR)",
                    "growth_rate": "22% MoM over last 5 months",
                    "cac_ltv": "CAC $420 / LTV $4,800 (11.4x)",
                    "burn_and_runway": "$28K/mo net burn, 18 months post-seed",
                    "funding_ask": "$750K Seed Round",
                },
                "slides_summary": [
                    {
                        "slide_number": 1,
                        "title": "AgroGrid — Smart Mandi & Cold-Chain OS",
                        "word_count": 28,
                        "has_low_text": False,
                        "snippet": "Seed Pitch Deck | Bharat Agri-Supply Chain Automation...",
                    }
                ],
                "analyzed_at": "2026-12-18T10:00:00+00:00",
            }
        }
    }


class AskDeckRequest(BaseModel):
    """Investor question targeting a previously analyzed pitch deck."""

    deck_id: str = Field(..., min_length=1, description="Deck ID returned by POST /analyze-deck")
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Investor due-diligence question",
    )
    top_k: int = Field(default=4, ge=1, le=10, description="Number of slide chunks to retrieve")

    model_config = {
        "json_schema_extra": {
            "example": {
                "deck_id": "sample_pitch_deck",
                "question": "What are the startup's CAC, LTV, and gross margin?",
                "top_k": 4,
            }
        }
    }


class SlideCitation(BaseModel):
    """Exact slide citation supporting an answer from the pitch deck."""

    slide_number: int = Field(..., ge=1)
    slide_title: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    excerpt: str


class AskDeckResponse(BaseModel):
    """Grounded investor Q&A answer with slide-level citations."""

    deck_id: str
    question: str
    answer: str
    confidence: Literal["high", "medium", "low"]
    mode: Literal["gemini", "mock"]
    citations: list[SlideCitation]


class DeckListItem(BaseModel):
    """Summary entry for an indexed pitch deck."""

    deck_id: str
    filename: str
    total_slides: int
    founder_score: int
    readiness_tier: str
    analyzed_at: str


class DeckListResponse(BaseModel):
    """List of indexed pitch decks currently stored in FAISS."""

    count: int
    decks: list[DeckListItem]


class HealthResponse(BaseModel):
    """API health and runtime configuration status."""

    status: Literal["ok"]
    app_name: str
    version: str
    mode: Literal["gemini", "mock"]
    llm_model: str
    embedding_model: str
    indexed_decks: int
