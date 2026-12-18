# PitchLenz — AI Pitch Deck Analyzer & Investor Q&A API

> **Automated startup pitch deck due diligence:** Extracts slide-by-slide structure from PDF pitch decks, computes a structured VC readiness **Founder Score**, flags missing financial/traction information, and powers RAG-based investor Q&A with exact slide-level citations.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF)
![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)
![PyMuPDF](https://img.shields.io/badge/PDF-PyMuPDF-E34F26)

---

## Why PitchLenz Exists (Meaning & Use Case)

Early-stage investors, incubators, and startup matchmaking platforms receive hundreds of pitch decks every week, while first-time founders often pitch without knowing what key diligence numbers are missing.

**PitchLenz** solves both sides of that problem:
- **For Founders:** Upload a pitch deck PDF and get an instant, structured **Founder Score (0–100)** across 6 VC evaluation dimensions (*Problem, Market, Traction, Financials, Team, Moat & GTM*), plus concrete **Missing Info Flags** (e.g., missing CAC/LTV, unclear runway, or missing cohort retention) and actionable fixes.
- **For Investors & Analysts:** Ask natural-language due-diligence questions (*"What are the CAC, LTV, and monthly burn rate?"* or *"What is the TAM/SAM/SOM?"*) and receive grounded answers backed by **exact slide numbers and excerpts**, eliminating manual skimming across 15–20 slides.

---

## Tech Stack & Why Each Technology Was Chosen

| Layer | Technology | Role & Why It Is Used in PitchLenz |
| :--- | :--- | :--- |
| **API & Web Server** | **FastAPI** + **Uvicorn** | Serves typed REST endpoints, auto-generates interactive Swagger UI (`/docs`), and delivers the single-page Web Dashboard (`/`). |
| **Data Validation** | **Pydantic v2** + **pydantic-settings** | Enforces strict request/response schemas (`DeckAnalysisResponse`, `AskDeckResponse`) and loads `.env` configuration safely. |
| **PDF Parsing** | **PyMuPDF (`pymupdf`)** | Parses multi-page pitch deck PDFs slide-by-slide, inspects font span sizes to infer slide titles, normalizes text, and detects low-text image slides. |
| **Embeddings & LLM** | **Google Gemini (`google-genai`)** | Uses `gemini-embedding-001` for semantic slide/query embeddings and `gemini-3.5-flash` with JSON `response_schema` to guarantee structured Founder Score outputs and citation-grounded RAG answers. |
| **Vector Database** | **FAISS (`IndexFlatIP`)** | Stores L2-normalized slide chunk embeddings on disk per deck (`data/indices/<deck_id>/index.faiss`) so inner-product search computes exact cosine similarity with sub-millisecond retrieval. |
| **Offline Fallback** | **Deterministic Mock Client** | Automatically activates when `GEMINI_API_KEY` is unset (`LLM_MODE=auto`), using domain-concept hashing (384-dim vectors) and regex/rubric scoring so reviewers can test every endpoint offline. |
| **Testing & Sample Data** | **pytest** + **ReportLab** | Verifies PDF extraction, chunking, FAISS persistence, API routes, and mocked Gemini schemas (`tests/`), and generates a realistic 10-slide sample deck (`sample_data/sample_pitch_deck.pdf`). |

---

## Architecture & Data Flow

```text
Pitch Deck PDF
   │
   ▼
PyMuPDF Slide Extractor (app/services/pdf_extractor.py)
   ├─► Extracts per-slide text, word counts, and font-size-inferred titles
   │
   ├──► Slide-Aware Chunker (app/services/chunker.py)
   │       └─► Splits long slides with overlap while preserving slide_number + slide_title
   │             │
   │             ▼
   │       Embeddings (gemini-embedding-001 or 384-d mock) ──► FAISS IndexFlatIP (data/indices/)
   │                                                                │
   └──► Structured Evaluator (gemini-3.5-flash or heuristic mock)  │
            │                                                       ▼
            ▼                                               POST /ask-deck
     POST /analyze-deck                               (Top-k FAISS retrieval +
     (Founder Score, Category Scores,                  grounded LLM answer with
      Missing Info Flags, Key Metrics)                 exact slide citations)
```

---

## UI Screenshots

### 1. Founder Score & Extracted Metrics Overview (`gemini-3.5-flash` Live Mode)
Displays the **85 / 100 (`Investor Ready`)** Founder Score, executive summary, 6-dimension performance curve, and extracted financial KPIs (`$750,000 Seed Round`, `TAM/SAM/SOM`, `$18,000 MRR`, `CAC/LTV`, `Burn & Runway`) from `sample_data/sample_pitch_deck.pdf`.

![PitchLenz Overview Dashboard](docs/screenshots/overview-dashboard.jpg)

### 2. Dimension Breakdown, Readiness Gauge & Investor Q&A (FAISS RAG)
Shows the 6 VC scoring criteria bars (*Problem, Market, Traction, Financials, Team, Moat*), the semicircular Readiness Gauge, horizontal Diligence Flags, and the inline **Investor Q&A** panel with quick due-diligence prompts.

![PitchLenz Dimension Breakdown and Q&A](docs/screenshots/dimension-breakdown-qa.png)

### 3. Slide-by-Slide PyMuPDF Extraction View
Lists every extracted slide with inferred title, word count, and text preview so analysts can verify exactly what was indexed into FAISS.

![PitchLenz Extracted Slides](docs/screenshots/extracted-slides.jpg)

---

## Features & API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Web Dashboard (1-click sample deck, drag-and-drop PDF upload, visual Founder Score breakdown, and Investor Q&A UI). |
| `POST` | `/analyze-deck` | Uploads a pitch deck PDF, extracts slides, indexes chunks in FAISS, and returns a structured JSON **Founder Score** (`0–100`), category scores, extracted financial metrics, and **Missing Info Flags**. |
| `POST` | `/analyze-sample` | Analyzes the bundled 10-slide AgroGrid sample pitch deck (`sample_data/sample_pitch_deck.pdf`) in one click. |
| `POST` | `/ask-deck` | Runs FAISS semantic retrieval on an indexed deck and answers investor due-diligence questions with exact slide citations. |
| `GET` | `/decks` | Lists all indexed pitch decks stored in the local FAISS directory. |
| `GET` | `/decks/{deck_id}` | Retrieves the saved Founder Score analysis for a previously indexed deck. |
| `DELETE` | `/decks/{deck_id}` | Removes an indexed deck and its FAISS artifacts from disk. |
| `GET` | `/health` | Reports API health, active LLM mode (`gemini` or `mock`), model names, and indexed deck count. |

---

## My Role

**Solo Developer (End-to-End Architecture & Implementation)**
- Built slide-level PDF extraction and font-size title inference with **PyMuPDF** (`app/services/pdf_extractor.py`).
- Implemented slide-aware overlapping chunking that preserves slide citations (`app/services/chunker.py`).
- Built persistent per-deck **FAISS** cosine-similarity indexing (`IndexFlatIP` with L2 normalization) and metadata storage (`app/services/vector_store.py`).
- Engineered structured JSON **Founder Score** evaluation and citation-grounded RAG prompts using **Google Gemini (`google-genai`)** structured outputs, plus a deterministic offline `mock` mode (`app/services/llm_client.py`).
- Built typed **FastAPI** endpoints, the interactive Web Dashboard (`app/static/index.html`), the sample pitch deck generator (`scripts/generate_sample_deck.py`), and the `pytest` suite (`tests/`).

---

## Local Setup & Quickstart

### 1. Clone and install dependencies
```bash
git clone https://github.com/AbbasNala/PitchLenz.git
cd PitchLenz
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
- **With Gemini API (Recommended):** Set `GEMINI_API_KEY=<your_google_ai_studio_key>` in `.env` (`GEMINI_MODEL=gemini-3.5-flash`, `LLM_MODE=auto`).
- **Zero-Key Offline Demo Mode:** Leave `GEMINI_API_KEY` blank (`LLM_MODE=auto` automatically falls back to deterministic local embeddings & heuristic scoring).

### 3. Run the FastAPI server
```bash
uvicorn main:app --reload
```
- **Interactive Web Dashboard:** Open **http://127.0.0.1:8000/** to upload a PDF (or click **"Try Sample Deck (AgroGrid Seed Deck)"**), inspect the visual Founder Score, and ask Investor Q&A questions.
- **Swagger API Docs:** Open **http://127.0.0.1:8000/docs** for raw OpenAPI testing.

---

## Sample API Requests & Verified Outputs

A 10-slide B2B agri-supply startup pitch deck (**AgroGrid**) is committed at `sample_data/sample_pitch_deck.pdf`.

### Analyze the sample pitch deck (`POST /analyze-deck`)
```bash
curl -X POST "http://127.0.0.1:8000/analyze-deck" \
  -F "file=@sample_data/sample_pitch_deck.pdf" \
  -F "deck_id=agrogrid-seed"
```

<details>
<summary>Sample JSON Output — Founder Score & Extracted Metrics</summary>

```json
{
  "deck_id": "agrogrid-seed",
  "filename": "sample_pitch_deck.pdf",
  "total_slides": 10,
  "indexed_chunks": 10,
  "mode": "mock",
  "founder_score": 82,
  "readiness_tier": "Investor Ready",
  "category_scores": {
    "problem": { "score": 76, "rationale": "Covered on slide(s) 2 with quantitative metrics.", "evidence_slides": [2] },
    "market": { "score": 88, "rationale": "Covered on slide(s) 4, 5 with quantitative metrics.", "evidence_slides": [4, 5] },
    "traction": { "score": 90, "rationale": "Covered on slide(s) 6, 7, 8 with quantitative metrics.", "evidence_slides": [6, 7, 8] },
    "financials": { "score": 90, "rationale": "Covered on slide(s) 2, 7, 8 with quantitative metrics.", "evidence_slides": [2, 7, 8] },
    "team": { "score": 78, "rationale": "Covered on slide(s) 1, 9; could benefit from stronger numerical backing.", "evidence_slides": [1, 9] },
    "moat_gtm": { "score": 78, "rationale": "Covered on slide(s) 5, 10; could benefit from stronger numerical backing.", "evidence_slides": [5, 10] }
  },
  "missing_info_flags": [
    {
      "category": "Traction",
      "severity": "low",
      "issue": "Cohort-level retention or net revenue retention (NRR) could be detailed further.",
      "recommendation": "Include 3-month and 6-month customer retention curves in the appendix."
    }
  ],
  "key_metrics_extracted": {
    "tam_sam_som": "TAM: $48B Indian B2B perishable agri-commerce & cold-chain logistics market (13.4% CAGR)",
    "revenue_or_arr": "Current Revenue: $18,000 MRR ($216,000 annualized ARR) across 42 active FPOs and 14 buyers",
    "growth_rate": "22% MoM GMV growth over the last 5 consecutive months",
    "cac_ltv": "Customer Acquisition Cost (CAC): $420 per onboarded FPO/buyer cluster",
    "burn_and_runway": "Monthly Net Burn: $28,000/month with $190,000 current cash reserves (~6.8 months runway)",
    "funding_ask": "Raising $750K Seed Round"
  }
}
```

</details>

### Ask an investor due-diligence question (`POST /ask-deck`)
```bash
curl -X POST "http://127.0.0.1:8000/ask-deck" \
  -H "Content-Type: application/json" \
  -d '{
    "deck_id": "agrogrid-seed",
    "question": "What are the startup CAC, LTV, and monthly burn rate?",
    "top_k": 3
  }'
```

<details>
<summary>Sample JSON Output — Grounded Answer with Slide Citations</summary>

```json
{
  "deck_id": "agrogrid-seed",
  "question": "What are the startup CAC, LTV, and monthly burn rate?",
  "answer": "Based on the pitch deck: Lifetime Value (LTV): $4,800 over 30 months (LTV:CAC ratio of 11.4x; payback in 4.2 months). (Slide 8); Monthly Net Burn: $28,000/month with $190,000 current cash reserves (~6.8 months runway). (Slide 8); Transaction Take-Rate: 3.5% marketplace & logistics orchestration fee on GMV. (Slide 7); Blended Gross Margin: 74% across SaaS and platform take-rate revenue. (Slide 7).",
  "confidence": "medium",
  "mode": "mock",
  "citations": [
    {
      "slide_number": 7,
      "slide_title": "Business Model & Revenue Streams",
      "relevance_score": 0.208,
      "excerpt": "Business Model & Revenue Streams SLIDE 7 / 10 • Transaction Take-Rate: 3.5% marketplace & logistics orchestration fee on GMV..."
    },
    {
      "slide_number": 8,
      "slide_title": "Unit Economics & Financial Projections",
      "relevance_score": 0.1689,
      "excerpt": "Unit Economics & Financial Projections SLIDE 8 / 10 • Customer Acquisition Cost (CAC): $420 per onboarded FPO/buyer cluster..."
    }
  ]
}
```

</details>

---

## Project Structure

```text
PitchLenz/
├── app/
│   ├── config.py                  # Pydantic settings & Gemini/mock mode resolution
│   ├── main.py                    # FastAPI app, Web UI route, and API endpoints
│   ├── schemas.py                 # Typed request/response schemas & OpenAPI examples
│   ├── static/
│   │   └── index.html             # Single-page Web Dashboard UI
│   └── services/
│       ├── analyzer.py            # End-to-end extraction -> FAISS index -> scoring pipeline
│       ├── chunker.py             # Slide-aware overlapping text chunker
│       ├── llm_client.py          # Google Gemini (google-genai) + deterministic mock client
│       ├── pdf_extractor.py       # PyMuPDF slide text & title extractor
│       ├── qa.py                  # FAISS retrieval + cited investor Q&A service
│       └── vector_store.py        # Persistent per-deck FAISS IndexFlatIP store
├── sample_data/
│   └── sample_pitch_deck.pdf      # 10-slide sample pitch deck for instant testing
├── scripts/
│   └── generate_sample_deck.py    # Script to regenerate sample_pitch_deck.pdf
├── tests/
│   ├── test_api.py                # FastAPI integration tests
│   ├── test_gemini_client_mocked.py
│   ├── test_pdf_and_chunker.py
│   └── test_vector_store.py
├── main.py                        # Root uvicorn entrypoint
├── pyproject.toml                 # Pytest configuration
├── .env.example
└── requirements.txt
```

---

## Running Tests

```bash
pytest -v
```
