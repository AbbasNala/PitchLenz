"""FastAPI entrypoint and HTTP endpoints for PitchLenz."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import Settings, get_settings
from app.schemas import (
    AskDeckRequest,
    AskDeckResponse,
    DeckAnalysisResponse,
    DeckListResponse,
    HealthResponse,
)
from app.services.analyzer import analyze_and_index_deck
from app.services.llm_client import build_llm_client
from app.services.qa import answer_deck_question
from app.services.vector_store import DeckNotFoundError, FAISSVectorStore

settings = get_settings()

app = FastAPI(
    title="PitchLenz — AI Pitch Deck Analyzer & Investor Q&A API",
    description=(
        "Extracts slide-level structure from startup pitch deck PDFs, generates a structured "
        "VC readiness / Founder Score report, indexes slides in FAISS, and powers RAG-based "
        "investor due-diligence Q&A with exact slide citations."
    ),
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAMPLE_DECK_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "sample_pitch_deck.pdf"


def get_vector_store(cfg: Annotated[Settings, Depends(get_settings)]) -> FAISSVectorStore:
    """Provide a configured FAISS vector store instance."""
    return FAISSVectorStore(cfg.index_dir)


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the interactive PitchLenz web UI."""
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
) -> HealthResponse:
    """Return service status, active LLM mode, configured models, and indexed deck count."""
    return HealthResponse(
        status="ok",
        app_name=cfg.app_name,
        version=cfg.app_version,
        mode=cfg.resolved_mode,
        llm_model=cfg.gemini_model if cfg.resolved_mode == "gemini" else "mock-heuristic-v1",
        embedding_model=(
            cfg.gemini_embedding_model if cfg.resolved_mode == "gemini" else "mock-concept-hash-384d"
        ),
        indexed_decks=len(store.list_decks()),
    )


@app.post(
    "/analyze-deck",
    response_model=DeckAnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Pitch Deck Intelligence"],
)
async def analyze_deck(
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
    file: UploadFile = File(..., description="Startup pitch deck in PDF format"),
    deck_id: str | None = Form(
        default=None,
        description="Optional custom slug for the deck (auto-generated from filename if omitted)",
    ),
) -> DeckAnalysisResponse:
    """Extract slide text, compute Founder Score + missing info flags, and index slides in FAISS."""
    filename = file.filename or "pitch_deck.pdf"
    if not filename.lower().endswith(".pdf") and file.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF pitch decks (.pdf) are supported.",
        )

    pdf_bytes = await file.read()
    max_bytes = cfg.max_upload_mb * 1024 * 1024
    if len(pdf_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds maximum allowed size of {cfg.max_upload_mb} MB.",
        )

    try:
        llm_client = build_llm_client(cfg)
        return analyze_and_index_deck(
            pdf_bytes=pdf_bytes,
            filename=filename,
            settings=cfg,
            llm_client=llm_client,
            vector_store=store,
            requested_deck_id=deck_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to analyze pitch deck: {exc}",
        ) from exc


@app.post(
    "/analyze-sample",
    response_model=DeckAnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Pitch Deck Intelligence"],
)
def analyze_sample_deck(
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
) -> DeckAnalysisResponse:
    """Analyze the bundled AgroGrid sample pitch deck in one click."""
    if not _SAMPLE_DECK_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample pitch deck PDF was not found on disk.",
        )
    try:
        llm_client = build_llm_client(cfg)
        return analyze_and_index_deck(
            pdf_bytes=_SAMPLE_DECK_PATH.read_bytes(),
            filename=_SAMPLE_DECK_PATH.name,
            settings=cfg,
            llm_client=llm_client,
            vector_store=store,
            requested_deck_id="agrogrid-sample",
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to analyze sample pitch deck: {exc}",
        ) from exc


@app.post(
    "/ask-deck",
    response_model=AskDeckResponse,
    status_code=status.HTTP_200_OK,
    tags=["Pitch Deck Intelligence"],
)
def ask_deck(
    payload: AskDeckRequest,
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
) -> AskDeckResponse:
    """Answer an investor due-diligence question using FAISS RAG with exact slide citations."""
    try:
        return answer_deck_question(
            deck_id=payload.deck_id,
            question=payload.question,
            top_k=payload.top_k,
            settings=cfg,
            vector_store=store,
        )
    except DeckNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to answer question: {exc}",
        ) from exc


@app.get("/decks", response_model=DeckListResponse, tags=["Deck Management"])
def list_decks(
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
) -> DeckListResponse:
    """List all pitch decks currently indexed in the local FAISS vector store."""
    decks = store.list_decks()
    return DeckListResponse(count=len(decks), decks=decks)


@app.get("/decks/{deck_id}", response_model=DeckAnalysisResponse, tags=["Deck Management"])
def get_deck(
    deck_id: str,
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
) -> DeckAnalysisResponse:
    """Retrieve the saved Founder Score analysis for an indexed pitch deck."""
    try:
        return store.get_deck_analysis(deck_id)
    except DeckNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.delete("/decks/{deck_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Deck Management"])
def delete_deck(
    deck_id: str,
    store: Annotated[FAISSVectorStore, Depends(get_vector_store)],
) -> None:
    """Delete an indexed pitch deck from the local FAISS store."""
    try:
        store.delete_deck(deck_id)
    except DeckNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
