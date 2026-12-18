"""FAISS-backed persistent vector store for per-deck slide chunk retrieval."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil

import numpy as np
import faiss

from app.schemas import DeckAnalysisResponse, DeckListItem
from app.services.chunker import SlideChunk


class DeckNotFoundError(FileNotFoundError):
    """Raised when a requested deck_id does not exist in the vector store."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A slide chunk returned from FAISS similarity search."""

    chunk_id: str
    slide_number: int
    slide_title: str
    text: str
    score: float


_SAFE_DECK_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_deck_id(raw_id: str) -> str:
    """Normalize a deck identifier into a filesystem-safe slug."""
    cleaned = _SAFE_DECK_ID_RE.sub("-", raw_id.strip()).strip("-_").lower()
    if not cleaned:
        raise ValueError("deck_id must contain at least one alphanumeric character.")
    return cleaned[:80]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 norm so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class FAISSVectorStore:
    """Manages per-deck FAISS IndexFlatIP indices and JSON metadata on disk."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _deck_dir(self, deck_id: str) -> Path:
        safe_id = sanitize_deck_id(deck_id)
        target = (self.base_dir / safe_id).resolve()
        if self.base_dir.resolve() not in target.parents:
            raise ValueError("Invalid deck_id path.")
        return target

    def save_deck(
        self,
        deck_id: str,
        chunks: list[SlideChunk],
        embeddings: np.ndarray,
        analysis: DeckAnalysisResponse,
    ) -> None:
        """Build and persist a FAISS index alongside chunk and analysis metadata."""
        if not chunks:
            raise ValueError("Cannot index an empty chunk list.")
        normalized = _l2_normalize(embeddings)
        if normalized.shape[0] != len(chunks):
            raise ValueError("Embeddings count does not match chunk count.")

        deck_dir = self._deck_dir(deck_id)
        deck_dir.mkdir(parents=True, exist_ok=True)

        dim = int(normalized.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(normalized)

        faiss.write_index(index, str(deck_dir / "index.faiss"))
        (deck_dir / "chunks.json").write_text(
            json.dumps([asdict(c) for c in chunks], indent=2),
            encoding="utf-8",
        )
        (deck_dir / "analysis.json").write_text(
            analysis.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (deck_dir / "meta.json").write_text(
            json.dumps({"dim": dim, "mode": analysis.mode, "total_chunks": len(chunks)}, indent=2),
            encoding="utf-8",
        )

    def get_deck_meta(self, deck_id: str) -> dict:
        """Load stored index metadata (including embedding mode and dimension)."""
        deck_dir = self._deck_dir(deck_id)
        meta_path = deck_dir / "meta.json"
        if not meta_path.exists():
            raise DeckNotFoundError(f"Deck '{deck_id}' not found. Analyze it first via POST /analyze-deck.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def get_deck_analysis(self, deck_id: str) -> DeckAnalysisResponse:
        """Load saved DeckAnalysisResponse for an indexed pitch deck."""
        deck_dir = self._deck_dir(deck_id)
        analysis_path = deck_dir / "analysis.json"
        if not analysis_path.exists():
            raise DeckNotFoundError(f"Deck '{deck_id}' not found. Analyze it first via POST /analyze-deck.")
        return DeckAnalysisResponse.model_validate_json(analysis_path.read_text(encoding="utf-8"))

    def search(self, deck_id: str, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        """Search a deck's FAISS index for the top-k most relevant slide chunks."""
        deck_dir = self._deck_dir(deck_id)
        index_path = deck_dir / "index.faiss"
        chunks_path = deck_dir / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise DeckNotFoundError(f"Deck '{deck_id}' not found. Analyze it first via POST /analyze-deck.")

        index = faiss.read_index(str(index_path))
        chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))

        query_vec = _l2_normalize(query_embedding)
        if query_vec.shape[1] != index.d:
            raise ValueError(
                f"Query embedding dim ({query_vec.shape[1]}) does not match deck index dim ({index.d}). "
                "Ensure LLM_MODE matches the mode used when the deck was indexed."
            )

        k = min(max(top_k, 1), len(chunks_data))
        scores, indices = index.search(query_vec, k)

        results: list[RetrievedChunk] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(chunks_data):
                continue
            item = chunks_data[idx]
            clamped_score = float(max(0.0, min(1.0, raw_score)))
            results.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    slide_number=int(item["slide_number"]),
                    slide_title=item["slide_title"],
                    text=item["text"],
                    score=round(clamped_score, 4),
                )
            )
        return results

    def list_decks(self) -> list[DeckListItem]:
        """Return summary metadata for all indexed decks sorted by newest first."""
        items: list[DeckListItem] = []
        if not self.base_dir.exists():
            return items

        for entry in self.base_dir.iterdir():
            analysis_path = entry / "analysis.json"
            if not entry.is_dir() or not analysis_path.exists():
                continue
            try:
                data = json.loads(analysis_path.read_text(encoding="utf-8"))
                items.append(
                    DeckListItem(
                        deck_id=data["deck_id"],
                        filename=data["filename"],
                        total_slides=int(data["total_slides"]),
                        founder_score=int(data["founder_score"]),
                        readiness_tier=data["readiness_tier"],
                        analyzed_at=data["analyzed_at"],
                    )
                )
            except Exception:
                continue

        items.sort(key=lambda d: d.analyzed_at, reverse=True)
        return items

    def delete_deck(self, deck_id: str) -> None:
        """Delete a persisted deck index and its metadata."""
        deck_dir = self._deck_dir(deck_id)
        if not deck_dir.exists():
            raise DeckNotFoundError(f"Deck '{deck_id}' not found.")
        shutil.rmtree(deck_dir)
