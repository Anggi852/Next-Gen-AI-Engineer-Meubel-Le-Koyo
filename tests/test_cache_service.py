from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.cache_service import FAQCacheService, faq_cache
from app.services.gemini_service import gemini_service
from app.services.product_service import product_service

client = TestClient(app)


def test_cache_separates_identical_query_with_different_history():
    cache = FAQCacheService()
    query = "Berapa lama estimasi pengerjaannya?"
    history_ready = [
        {"role": "user", "content": "Saya mau beli lemari stok siap pakai"},
        {"role": "assistant", "content": "Kami punya lemari stok toko."},
    ]
    history_custom = [
        {"role": "user", "content": "Saya mau nempa lemari custom plafon"},
        {"role": "assistant", "content": "Kami melayani pesanan custom plafon."},
    ]

    cache.set(query, {"reply": "3-7 hari kerja"}, history=history_ready)
    cache.set(query, {"reply": "30-45 hari kerja"}, history=history_custom)

    assert cache.get(query, history=history_ready) == {"reply": "3-7 hari kerja"}
    assert cache.get(query, history=history_custom) == {"reply": "30-45 hari kerja"}
    assert cache.get(query) is None


def test_cache_hits_same_query_and_same_history():
    cache = FAQCacheService()
    query = "Apakah bisa dikirim ke luar kota?"
    history = [
        {"role": "user", "content": "Saya tertarik lemari jati 3 pintu."},
        {"role": "assistant", "content": "Silakan Mas/Mbak, ada yang ingin ditanyakan?"},
    ]

    cache.set(query, {"reply": "Bisa antar wilayah Jambi dan antarprovinsi."}, history=history)

    assert cache.get(query, history=history) == {
        "reply": "Bisa antar wilayah Jambi dan antarprovinsi."
    }


def test_cache_only_considers_last_six_history_messages():
    cache = FAQCacheService()
    query = "Bagaimana finishing kayunya?"
    shared_tail = [
        {"role": "user", "content": f"Pesan {i}"}
        if i % 2 == 0
        else {"role": "assistant", "content": f"Balasan {i}"}
        for i in range(6)
    ]
    history_a = [{"role": "user", "content": "Konteks lama A"}] + shared_tail
    history_b = [{"role": "user", "content": "Konteks lama B"}] + shared_tail

    cache.set(query, {"reply": "Pelitur melamik natural, glossy, atau doff."}, history=history_a)

    assert cache.get(query, history=history_b) == {
        "reply": "Pelitur melamik natural, glossy, atau doff."
    }


def test_chat_endpoint_does_not_reuse_cache_across_different_history():
    faq_cache.clear()
    query = "Berapa lama estimasi pembuatan lemari jati?"
    history_ready = [
        {"role": "user", "content": "Saya mau beli lemari stok siap pakai"},
        {"role": "assistant", "content": "Baik, kami tersedia lemari stok toko."},
    ]
    history_custom = [
        {"role": "user", "content": "Saya mau pesan lemari custom plafon"},
        {"role": "assistant", "content": "Baik, kami melayani lemari custom plafon."},
    ]

    def fake_generate(prompt, retrieved_sources, chat_history=None, **kwargs):
        history_text = " ".join(m["content"] for m in (chat_history or []))
        if "custom plafon" in history_text:
            return "Untuk lemari custom plafon estimasinya 30-45 hari kerja."
        return "Untuk lemari stok toko estimasinya 3-7 hari kerja."

    with (
        patch.object(gemini_service, "generate_chat_response", side_effect=fake_generate) as mock_llm,
        patch.object(product_service, "recommend", return_value=[]),
    ):
        res_ready = client.post(
            "/api/v1/chat",
            json={"message": query, "history": history_ready, "session_id": "ctx-session-1"},
        )
        res_custom = client.post(
            "/api/v1/chat",
            json={"message": query, "history": history_custom, "session_id": "ctx-session-2"},
        )
        res_custom_repeat = client.post(
            "/api/v1/chat",
            json={"message": query, "history": history_custom, "session_id": "ctx-session-2"},
        )

    assert res_ready.status_code == 200
    assert res_custom.status_code == 200
    assert res_custom_repeat.status_code == 200

    data_ready = res_ready.json()
    data_custom = res_custom.json()
    data_custom_repeat = res_custom_repeat.json()

    assert data_ready["cached"] is False
    assert "3-7 hari kerja" in data_ready["reply"]

    assert data_custom["cached"] is False
    assert "30-45 hari kerja" in data_custom["reply"]

    assert data_custom_repeat["cached"] is True
    assert data_custom_repeat["reply"] == data_custom["reply"]
    assert mock_llm.call_count == 2
