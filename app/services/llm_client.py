"""LLM and embedding client implementations (Google Gemini + deterministic local mock)."""

from abc import ABC, abstractmethod
import hashlib
import re
from typing import Literal

from google import genai
from google.genai import types
import numpy as np
from pydantic import BaseModel, Field

from app.config import Settings
from app.schemas import CategoryScore, CategoryScores, ExtractedMetrics, MissingInfoFlag
from app.services.pdf_extractor import ExtractedSlide
from app.services.vector_store import RetrievedChunk


class StructuredDeckEvaluation(BaseModel):
    """Structured LLM output schema for pitch deck readiness scoring."""

    founder_score: int = Field(..., ge=0, le=100)
    readiness_tier: str
    executive_summary: str
    category_scores: CategoryScores
    missing_info_flags: list[MissingInfoFlag] = Field(default_factory=list)
    key_metrics_extracted: ExtractedMetrics


class StructuredRAGAnswer(BaseModel):
    """Structured LLM output schema for grounded slide Q&A."""

    answer: str
    cited_slides: list[int] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]


class BaseLLMClient(ABC):
    """Interface for embedding generation, deck scoring, and grounded RAG Q&A."""

    mode: Literal["gemini", "mock"]

    @abstractmethod
    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        """Generate float32 embeddings for a list of strings."""

    @abstractmethod
    def analyze_deck(self, slides: list[ExtractedSlide], filename: str) -> StructuredDeckEvaluation:
        """Evaluate a pitch deck and return a structured Founder Score report."""

    @abstractmethod
    def answer_question(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> StructuredRAGAnswer:
        """Answer an investor question strictly from retrieved slide chunks."""


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini API client using google-genai SDK."""

    mode: Literal["gemini", "mock"] = "gemini"

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key.strip():
            raise ValueError("GEMINI_API_KEY is required when running in gemini mode.")
        self._client = genai.Client(api_key=settings.gemini_api_key.strip())
        self._model = settings.gemini_model
        self._embedding_model = settings.gemini_embedding_model

    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        response = self._client.models.embed_content(
            model=self._embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors = [emb.values for emb in response.embeddings]
        return np.asarray(vectors, dtype=np.float32)

    def analyze_deck(self, slides: list[ExtractedSlide], filename: str) -> StructuredDeckEvaluation:
        deck_transcript = "\n\n".join(
            f"=== SLIDE {s.slide_number} (Title: {s.title}) ===\n{s.text}" for s in slides
        )
        prompt = f"""You are a senior VC investment analyst evaluating a startup pitch deck for Venture Launcher.
Analyze the following slide-by-slide pitch deck extracted from '{filename}'.

Scoring rubric (0-100):
- problem (weight 15%): Clarity, urgency, and quantification of the customer pain point.
- market (weight 15%): Credibility of TAM/SAM/SOM sizing and bottom-up validation.
- traction (weight 25%): Concrete revenue, active users, pilots, MoM growth, or retention proof.
- financials (weight 20%): Unit economics (CAC, LTV, gross margin), burn, runway, and clear use of funds.
- team (weight 15%): Relevant domain expertise, execution history, and key role coverage.
- moat_gtm (weight 10%): Defensibility, distribution channels, and go-to-market clarity.

Instructions:
1. Compute `founder_score` (0-100) reflecting the weighted strength of the deck.
2. Set `readiness_tier` to one of: "Investor Ready" (>=80), "Promising - Needs Refinement" (60-79), or "Early Draft" (<60).
3. Cite exact 1-based `evidence_slides` for each category score.
4. Populate `missing_info_flags` with specific diligence gaps (e.g., missing CAC/LTV, churn, competitive moat, cap table, or use of funds) and actionable recommendations.
5. Extract concrete figures into `key_metrics_extracted` (use null if genuinely absent from the deck; never invent numbers).

PITCH DECK TRANSCRIPT:
{deck_transcript}
"""
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=StructuredDeckEvaluation,
            ),
        )
        return StructuredDeckEvaluation.model_validate_json(response.text)

    def answer_question(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> StructuredRAGAnswer:
        context = "\n\n".join(
            f"[Slide {c.slide_number} — {c.slide_title} | Similarity: {c.score:.2f}]\n{c.text}"
            for c in retrieved_chunks
        )
        prompt = f"""You are an AI investor due-diligence assistant.
Answer the investor's question using ONLY the retrieved pitch deck slide excerpts below.

Rules:
- Be concise, factual, and quantitative whenever numbers appear in the excerpts.
- Cite specific slide numbers inline like (Slide 6) and list all supporting slide numbers in `cited_slides`.
- If the excerpts do not contain the requested information, state clearly what is missing from the deck and set `confidence` to "low".
- Never fabricate metrics or facts outside the excerpts.

RETRIEVED SLIDE EXCERPTS:
{context}

INVESTOR QUESTION:
{question}
"""
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=StructuredRAGAnswer,
            ),
        )
        return StructuredRAGAnswer.model_validate_json(response.text)


# --- Deterministic Local Mock Client (offline / zero-API-key mode) ---

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_CONCEPT_BUCKETS: dict[str, list[str]] = {
    "unit_economics": ["cac", "ltv", "payback", "margin", "gross", "economics", "arpu", "churn"],
    "revenue": ["revenue", "mrr", "arr", "pricing", "subscription", "saas", "monetization", "fee", "commission"],
    "market": ["tam", "sam", "som", "market", "billion", "cagr", "industry", "addressable"],
    "traction": ["traction", "pilot", "customers", "users", "growth", "mom", "retention", "active", "fpo"],
    "funding": ["ask", "raise", "seed", "runway", "burn", "allocation", "funds", "valuation", "round"],
    "problem": ["problem", "pain", "challenge", "waste", "inefficiency", "fragmented", "delay", "loss"],
    "solution": ["solution", "platform", "product", "workflow", "ai", "automation", "engine", "dashboard"],
    "team": ["team", "founder", "ceo", "cto", "experience", "alumni", "advisor", "built"],
    "competition": ["moat", "competitor", "competition", "defensibility", "advantage", "network", "gtm", "channel"],
}


class MockLLMClient(BaseLLMClient):
    """Deterministic offline client for testing and zero-key evaluation."""

    mode: Literal["gemini", "mock"] = "mock"

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        # Reserve first 32 dimensions for semantic concept buckets so synonyms align in FAISS
        for bucket_idx, (_, keywords) in enumerate(_CONCEPT_BUCKETS.items()):
            hits = sum(1 for tok in tokens if tok in keywords)
            if hits:
                vec[bucket_idx] += 2.5 * np.log1p(hits)

        # Hash unigrams and bigrams into remaining dimensions
        offset = 32
        span = self._dim - offset
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = offset + (val % span)
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            weight = 1.5 if "_" in feat else 1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        return np.vstack([self._embed_single(t) for t in texts]).astype(np.float32)

    @staticmethod
    def _find_slides(slides: list[ExtractedSlide], keywords: list[str]) -> list[int]:
        pattern = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keywords) + r")\b", re.IGNORECASE)
        scored: list[tuple[int, int]] = []
        for s in slides:
            haystack = f"{s.title} {s.text}"
            matches = len(pattern.findall(haystack))
            if matches:
                scored.append((matches, s.slide_number))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [snum for _, snum in scored[:3]]

    @staticmethod
    def _extract_regex(full_text: str, pattern: str) -> str | None:
        m = re.search(pattern, full_text, flags=re.IGNORECASE)
        if not m:
            return None
        return m.group(0).strip().rstrip(".,;:")

    def _score_dimension(
        self,
        slides: list[ExtractedSlide],
        keywords: list[str],
        quant_bonus_pattern: str | None = None,
    ) -> tuple[int, list[int], str]:
        evidence = self._find_slides(slides, keywords)
        if not evidence:
            return 38, [], "Minimal or no explicit coverage detected in extracted slide text."

        combined = " ".join(s.text for s in slides if s.slide_number in evidence)
        kw_pattern = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keywords) + r")\b", re.IGNORECASE)
        hits = len(set(m.group(0).lower() for m in kw_pattern.finditer(combined)))
        base = min(78, 52 + hits * 6)
        has_quant = bool(quant_bonus_pattern and re.search(quant_bonus_pattern, combined, re.IGNORECASE))
        score = min(92, base + (12 if has_quant else 0))
        rationale = (
            f"Covered on slide(s) {', '.join(map(str, evidence))}"
            + (" with quantitative metrics." if has_quant else "; could benefit from stronger numerical backing.")
        )
        return score, evidence, rationale

    def analyze_deck(self, slides: list[ExtractedSlide], filename: str) -> StructuredDeckEvaluation:
        full_text = "\n".join(f"Slide {s.slide_number}: {s.title}\n{s.text}" for s in slides)

        prob_s, prob_ev, prob_rat = self._score_dimension(
            slides, ["problem", "pain", "challenge", "waste", "delay", "inefficiency"], r"\d+%"
        )
        mkt_s, mkt_ev, mkt_rat = self._score_dimension(
            slides, ["market", "tam", "sam", "som", "addressable"], r"(\$|\b)(tam|sam|som|\d+\s*(b|billion|m|million))"
        )
        tr_s, tr_ev, tr_rat = self._score_dimension(
            slides, ["traction", "mrr", "arr", "revenue", "pilot", "customers", "users", "growth"], r"(\$[\d,.]+|\d+%)"
        )
        fin_s, fin_ev, fin_rat = self._score_dimension(
            slides, ["cac", "ltv", "margin", "burn", "runway", "financial", "ask", "raise", "funds"], r"(\$[\d,.]+|\d+x|\d+\s*months)"
        )
        team_s, team_ev, team_rat = self._score_dimension(
            slides, ["team", "founder", "ceo", "cto", "experience", "advisor"]
        )
        moat_s, moat_ev, moat_rat = self._score_dimension(
            slides, ["moat", "competitor", "competition", "gtm", "go-to-market", "channel", "defensibility"]
        )

        founder_score = round(
            0.15 * prob_s
            + 0.15 * mkt_s
            + 0.25 * tr_s
            + 0.20 * fin_s
            + 0.15 * team_s
            + 0.10 * moat_s
        )
        if founder_score >= 80:
            tier = "Investor Ready"
        elif founder_score >= 60:
            tier = "Promising - Needs Refinement"
        else:
            tier = "Early Draft"

        tam = self._extract_regex(full_text, r"TAM:\s*[^\n]{5,110}")
        rev = self._extract_regex(full_text, r"(?:Current Revenue|MRR|ARR|Revenue):\s*[^\n]{4,110}")
        growth = self._extract_regex(full_text, r"\d+%\s*(?:MoM|YoY|growth)[^\n]{0,60}")
        cac_ltv = self._extract_regex(full_text, r"(?:Customer Acquisition Cost\s*\(CAC\)|CAC)[:\s]+[^\n]{4,110}")
        burn = self._extract_regex(full_text, r"(?:Monthly Net Burn|Burn|Runway)[:\s]+[^\n]{4,110}")
        ask = self._extract_regex(full_text, r"(?:Raising|Seed Ask|Funding Ask)[:\s]+[^\n]{4,90}")

        flags: list[MissingInfoFlag] = []
        if not cac_ltv:
            flags.append(
                MissingInfoFlag(
                    category="Financials",
                    severity="high",
                    issue="Customer acquisition cost (CAC) and lifetime value (LTV) are not clearly stated.",
                    recommendation="Add CAC, LTV, LTV:CAC ratio, and payback period to the unit economics slide.",
                )
            )
        if not tam:
            flags.append(
                MissingInfoFlag(
                    category="Market",
                    severity="medium",
                    issue="Explicit TAM/SAM/SOM breakdown was not detected.",
                    recommendation="Include a bottom-up TAM, SAM, and SOM calculation with cited sources.",
                )
            )
        if not ask:
            flags.append(
                MissingInfoFlag(
                    category="Financials",
                    severity="high",
                    issue="Funding ask and use-of-funds allocation are unclear.",
                    recommendation="State target round size, runway extension, and 18-month milestone allocation.",
                )
            )
        if not moat_ev:
            flags.append(
                MissingInfoFlag(
                    category="Moat & GTM",
                    severity="medium",
                    issue="Competitive landscape or defensibility moat lacks a dedicated slide.",
                    recommendation="Add a competitive positioning matrix and explain switching costs or data moat.",
                )
            )
        if not flags:
            flags.append(
                MissingInfoFlag(
                    category="Traction",
                    severity="low",
                    issue="Cohort-level retention or net revenue retention (NRR) could be detailed further.",
                    recommendation="Include 3-month and 6-month customer retention curves in the appendix.",
                )
            )

        summary = (
            f"Automated mock evaluation across {len(slides)} slides yielded a Founder Score of "
            f"{founder_score}/100 ({tier}). Strongest dimensions reflect documented "
            f"{'traction & unit economics' if tr_s >= 75 and fin_s >= 70 else 'problem & market framing'}."
        )

        return StructuredDeckEvaluation(
            founder_score=founder_score,
            readiness_tier=tier,
            executive_summary=summary,
            category_scores=CategoryScores(
                problem=CategoryScore(score=prob_s, rationale=prob_rat, evidence_slides=prob_ev),
                market=CategoryScore(score=mkt_s, rationale=mkt_rat, evidence_slides=mkt_ev),
                traction=CategoryScore(score=tr_s, rationale=tr_rat, evidence_slides=tr_ev),
                financials=CategoryScore(score=fin_s, rationale=fin_rat, evidence_slides=fin_ev),
                team=CategoryScore(score=team_s, rationale=team_rat, evidence_slides=team_ev),
                moat_gtm=CategoryScore(score=moat_s, rationale=moat_rat, evidence_slides=moat_ev),
            ),
            missing_info_flags=flags,
            key_metrics_extracted=ExtractedMetrics(
                tam_sam_som=tam,
                revenue_or_arr=rev,
                growth_rate=growth,
                cac_ltv=cac_ltv,
                burn_and_runway=burn,
                funding_ask=ask,
            ),
        )

    def answer_question(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> StructuredRAGAnswer:
        if not retrieved_chunks:
            return StructuredRAGAnswer(
                answer="No relevant slides were found in the indexed deck for this question.",
                cited_slides=[],
                confidence="low",
            )

        q_tokens = set(_TOKEN_RE.findall(question.lower())) - {
            "what", "is", "are", "the", "a", "an", "of", "for", "and", "or", "how", "does", "do", "in", "on", "to"
        }

        scored_lines: list[tuple[int, int, str]] = []
        for chunk in retrieved_chunks:
            body_lines = [line.strip() for line in chunk.text.splitlines() if line.strip() and not line.startswith("[Slide ")]
            for line in body_lines:
                line_tokens = set(_TOKEN_RE.findall(line.lower()))
                overlap = len(q_tokens & line_tokens)
                scored_lines.append((overlap, chunk.slide_number, line))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        best_lines = [item for item in scored_lines if item[0] > 0][:4]
        if not best_lines:
            best_lines = scored_lines[:3]

        cited_slides = sorted({slide_num for _, slide_num, _ in best_lines})
        if not cited_slides:
            cited_slides = sorted({c.slide_number for c in retrieved_chunks[:2]})

        bullet_summary = "; ".join(f"{text} (Slide {snum})" for _, snum, text in best_lines)
        top_score = retrieved_chunks[0].score
        confidence: Literal["high", "medium", "low"] = (
            "high" if top_score >= 0.35 and any(ov > 0 for ov, _, _ in best_lines) else "medium"
        )
        answer = f"Based on the pitch deck: {bullet_summary}."
        return StructuredRAGAnswer(
            answer=answer,
            cited_slides=cited_slides,
            confidence=confidence,
        )


def build_llm_client(settings: Settings, force_mode: Literal["gemini", "mock"] | None = None) -> BaseLLMClient:
    """Instantiate the active LLM client based on configuration or explicit mode."""
    target_mode = force_mode or settings.resolved_mode
    if target_mode == "gemini":
        return GeminiLLMClient(settings)
    return MockLLMClient(dim=settings.mock_embedding_dim)
