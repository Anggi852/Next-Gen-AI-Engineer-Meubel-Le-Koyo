from fastapi.testclient import TestClient

from app.main import app
from app.services.rag_service import PRICE_PATTERN
from app.services.vector_store import vector_store
from app.services.cache_service import faq_cache

client = TestClient(app)


def test_price_query_rejects_unrelated_sources(monkeypatch):
    faq_cache.clear()
    unrelated = [
        {
            "id_faq": "FAQ-20",
            "topik": "Perawatan Kayu Jati",
            "pertanyaan": "Bagaimana merawat kayu jati?",
            "jawaban": "Gunakan kain lembut dan minyak kayu.",
            "score": 0.56,
        },
        {
            "id_faq": "FAQ-03",
            "topik": "Sistem Bongkar Pasang",
            "pertanyaan": "Apa itu knock-down?",
            "jawaban": "Sistem bongkar pasang dengan baut.",
            "score": 0.53,
        },
    ]
    monkeypatch.setattr(vector_store, "search", lambda query, top_k=None: unrelated)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Berapa harga lemari kayu jati?", "history": [], "session_id": "price-gate-01"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []
    assert PRICE_PATTERN.search(data["reply"]) is None
    assert "Pak Nanang Suryadi" in data["reply"]
    assert data["whatsapp_action"]["recommended"] is True
    assert data["whatsapp_action"]["url"].startswith("https://wa.me/")


def test_price_query_uses_relevant_price_source(monkeypatch):
    faq_cache.clear()
    price_source = {
        "id_faq": "FAQ-PRICE-01",
        "topik": "Harga Lemari Jati",
        "pertanyaan": "Berapa harga lemari kayu jati?",
        "jawaban": "Harga lemari jati mulai dari Rp10.000.000 sesuai ukuran.",
        "score": 0.82,
    }
    monkeypatch.setattr(vector_store, "search", lambda query, top_k=None: [price_source])

    response = client.post(
        "/api/v1/chat",
        json={"message": "Berapa harga lemari kayu jati?", "history": [], "session_id": "price-gate-01"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["sources"][0]["id_faq"] == "FAQ-PRICE-01"
    assert data["reply"] != ""
