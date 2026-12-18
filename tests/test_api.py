"""End-to-end FastAPI endpoint tests for PitchLenz."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import Settings, get_settings
from app.main import app


SAMPLE_PDF = Path(__file__).resolve().parent.parent / "sample_data" / "sample_pitch_deck.pdf"


@pytest.fixture()
def client(tmp_path: Path):
    test_settings = Settings(
        llm_mode="mock",
        gemini_api_key="",
        index_dir=tmp_path / "indices",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_and_dashboard_endpoints(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] == "mock"
    assert data["indexed_decks"] == 0

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "PitchLenz" in ui_resp.text
    assert "/analyze-sample" in ui_resp.text


def test_analyze_sample_and_get_deck(client: TestClient) -> None:
    sample_resp = client.post("/analyze-sample")
    assert sample_resp.status_code == 200
    payload = sample_resp.json()
    assert payload["deck_id"] == "agrogrid-sample"
    assert payload["total_slides"] == 10

    saved_resp = client.get("/decks/agrogrid-sample")
    assert saved_resp.status_code == 200
    assert saved_resp.json()["founder_score"] == payload["founder_score"]


def test_analyze_and_ask_deck_flow(client: TestClient) -> None:
    with SAMPLE_PDF.open("rb") as fh:
        analyze_resp = client.post(
            "/analyze-deck",
            files={"file": ("sample_pitch_deck.pdf", fh, "application/pdf")},
            data={"deck_id": "agrogrid-demo"},
        )

    assert analyze_resp.status_code == 200
    analysis = analyze_resp.json()
    assert analysis["deck_id"] == "agrogrid-demo"
    assert analysis["total_slides"] == 10
    assert analysis["indexed_chunks"] >= 10
    assert 60 <= analysis["founder_score"] <= 100
    assert analysis["key_metrics_extracted"]["tam_sam_som"] is not None
    assert analysis["key_metrics_extracted"]["cac_ltv"] is not None

    # Ask about CAC / LTV -> should retrieve Slide 8
    qa_unit = client.post(
        "/ask-deck",
        json={
            "deck_id": "agrogrid-demo",
            "question": "What are the CAC, LTV, and monthly burn rate?",
            "top_k": 3,
        },
    )
    assert qa_unit.status_code == 200
    unit_data = qa_unit.json()
    assert any(c["slide_number"] == 8 for c in unit_data["citations"])
    assert "$420" in unit_data["answer"] or "4,800" in unit_data["answer"]

    # Ask about TAM / SAM / SOM -> should retrieve Slide 4
    qa_market = client.post(
        "/ask-deck",
        json={
            "deck_id": "agrogrid-demo",
            "question": "What is the TAM, SAM, and SOM market size?",
            "top_k": 3,
        },
    )
    assert qa_market.status_code == 200
    market_data = qa_market.json()
    assert any(c["slide_number"] == 4 for c in market_data["citations"])

    # List decks
    list_resp = client.get("/decks")
    assert list_resp.status_code == 200
    assert list_resp.json()["count"] == 1

    # Delete deck
    del_resp = client.delete("/decks/agrogrid-demo")
    assert del_resp.status_code == 204
    assert client.get("/decks").json()["count"] == 0


def test_error_handling_for_bad_file_and_missing_deck(client: TestClient) -> None:
    bad_upload = client.post(
        "/analyze-deck",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_upload.status_code == 400

    missing_qa = client.post(
        "/ask-deck",
        json={"deck_id": "does-not-exist", "question": "What is the revenue?"},
    )
    assert missing_qa.status_code == 404
