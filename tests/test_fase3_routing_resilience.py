import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from google.api_core.exceptions import DeadlineExceeded, ResourceExhausted

from app.main import app
from app.config import get_settings
from app.services.rag_service import rag_service
from app.services.gemini_service import GeminiService
from app.services.intent_classifier import svm_classifier
from app.services.guardrail_service import guardrail_service
from app.core.prompts import (
    format_rag_prompt,
    INTENT_GUIDELINES,
    INTENT_FEW_SHOTS,
    OUT_OF_SCOPE_RESPONSE,
    FALLBACK_RATE_LIMIT_RESPONSE
)
from app.schemas.chat import ChatRequest

client = TestClient(app)
settings = get_settings()


class TestFase3IntentRouting:
    """Test 1: Integrasi SVM classifier, thresholding, dan fallback guardrail."""

    def test_svm_prediction_structure(self):
        query = "Berapa lama pengerjaan lemari custom plafon?"
        intent, conf = svm_classifier.predict(query)
        assert intent in svm_classifier.INTENT_CLASSES
        assert 0.0 <= conf <= 1.0

    def test_hard_out_of_scope_guardrail_precedence(self):
        """Hard guardrail must intercept before ML classification and refuse contextually."""
        query = "Siapa presiden Indonesia saat ini?"
        assert guardrail_service.is_hard_out_of_scope(query) is True

        req = ChatRequest(message=query, history=[], session_id="test-session-001")
        res = rag_service.process_chat(req)
        assert res.is_out_of_scope is True
        assert res.intent == "out_of_scope"
        assert "Meubel Le' Koyo" in res.reply
        assert "presiden" in res.reply.lower()

    def test_svm_high_confidence_routing(self):
        """High confidence SVM prediction should determine intent."""
        query = "Bagaimana alur dan syarat sistem tabung Meubel Le' Koyo?"
        intent, conf = svm_classifier.predict(query)
        assert intent == "sistem_tabung"
        assert conf >= settings.intent_confidence_threshold

        req = ChatRequest(message=query, history=[], session_id="test-session-002")
        res = rag_service.process_chat(req)
        assert res.is_out_of_scope is False
        assert res.intent == "sistem_tabung"

    def test_low_confidence_fallback_to_rule_based(self):
        """When SVM confidence is below threshold, fallback to rule-based classifier."""
        # Query where SVM might be less confident but rule-based keyword exists
        query = "Apakah melayani pintu gebyok ukir jati?"
        # Mock svm_classifier.predict to return low confidence
        with patch.object(svm_classifier, "predict", return_value=("tanya_produk", 0.30)):
            req = ChatRequest(message=query, history=[], session_id="test-session-003")
            res = rag_service.process_chat(req)
            # Rule-based identifies gebyok as custom_order
            assert res.intent == "custom_order"
            assert res.is_out_of_scope is False

    def test_out_of_scope_always_enters_guardrail(self):
        """Any intent classified as out_of_scope must enter guardrail response."""
        queries = [
            "Bagaimana resep membuat nasi goreng spesial?",
            "Jelaskan rumus fisika kuantum partikel gelombang.",
            "Berapa skor sepak bola liga inggris tadi malam?"
        ]
        for i, q in enumerate(queries):
            req = ChatRequest(message=q, history=[], session_id=f"test-session-{100+i}")
            res = rag_service.process_chat(req)
            assert res.is_out_of_scope is True
            assert res.intent == "out_of_scope"
            assert res.sources == []
            assert res.whatsapp_action.recommended is False


class TestFase3PromptTemplatesAndFewShot:
    """Test 2: Prompt template dan few-shot per intent."""

    def test_all_in_scope_intents_have_guidelines(self):
        for intent in ["tanya_produk", "sistem_tabung", "custom_order"]:
            assert intent in INTENT_GUIDELINES
            assert len(INTENT_GUIDELINES[intent]) > 50

    def test_all_in_scope_intents_have_few_shots(self):
        for intent in ["tanya_produk", "sistem_tabung", "custom_order"]:
            assert intent in INTENT_FEW_SHOTS
            assert len(INTENT_FEW_SHOTS[intent]) >= 1
            assert "user" in INTENT_FEW_SHOTS[intent][0]
            assert "assistant" in INTENT_FEW_SHOTS[intent][0]

    def test_format_rag_prompt_injects_intent_guideline(self):
        context = "[Dokumen FAQ-05 - Sistem Tabung]\nJawaban: Tabungan tidak hangus."
        prompt_tabung = format_rag_prompt("Aturan tabung?", context, intent="sistem_tabung")
        assert "SISTEM TABUNG" in prompt_tabung
        assert "TANPA BUNGA" in prompt_tabung
        assert "CONTOH GAYA MENJAWAB (FEW-SHOT)" in prompt_tabung

        prompt_custom = format_rag_prompt("Bisa nempa lemari?", context, intent="custom_order")
        assert "CUSTOM ORDER" in prompt_custom
        assert "30-45 hari" in prompt_custom

        prompt_produk = format_rag_prompt("Bahan kayu apa?", context, intent="tanya_produk")
        assert "TANYA PRODUK" in prompt_produk
        assert "Jepara" in prompt_produk


class TestFase3GeminiResilienceAndFallbacks:
    """Test 3: Uji timeout, rate limit, quota, dan multi-level fallback Gemini."""

    @pytest.fixture
    def mock_sources(self):
        return [
            {
                "id_faq": "FAQ-01",
                "topik": "Bahan Baku & Asal Kayu",
                "pertanyaan": "Bahan kayu apa yang digunakan?",
                "jawaban": "Meubel Le' Koyo secara eksklusif menggunakan kayu jati dan mahoni pilihan dari Jepara.",
                "score": 0.85
            }
        ]

    def test_fallback_level_2_on_primary_timeout(self, mock_sources):
        """Primary timeout should trigger fallback model."""
        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc.groq_api_key = ""  # isolate Gemini fallback model test

        mock_primary = MagicMock()
        mock_primary.generate_content.side_effect = DeadlineExceeded("Primary model timeout")

        mock_fallback = MagicMock()
        fallback_resp = MagicMock()
        fallback_resp.text = "Jawaban dari fallback model Gemini 1.5 Pro."
        mock_fallback.generate_content.return_value = fallback_resp

        def get_model(model_name, **kwargs):
            if model_name == svc.model_name:
                return mock_primary
            return mock_fallback

        svc._client.models.generate_content.side_effect = lambda model, **kwargs: (
            mock_primary.generate_content(**kwargs) if model == svc.model_name
            else mock_fallback.generate_content(**kwargs)
        )
        result = svc.generate_chat_response("Pertanyaan user", mock_sources)
        assert result == "Jawaban dari fallback model Gemini 1.5 Pro."

    def test_fallback_level_2_groq_when_configured(self, mock_sources):
        """When GROQ_API_KEY is configured, Groq takes precedence as Level 2 fallback."""
        svc = GeminiService()
        svc._client_initialized = True
        svc.groq_api_key = "gsk_test_mock_key"

        mock_primary = MagicMock()
        mock_primary.generate_content.side_effect = DeadlineExceeded("Primary Gemini timeout")

        svc._client = MagicMock()
        svc._client.models.generate_content.side_effect = mock_primary.generate_content
        with patch.object(svc, "_call_groq", return_value="Jawaban dari Groq Llama 3.3 70B."):
            result = svc.generate_chat_response("Pertanyaan user", mock_sources)
            assert result == "Jawaban dari Groq Llama 3.3 70B."

    def test_fallback_level_3_on_rate_limit_quota_exhausted(self, mock_sources):
        """ResourceExhausted (HTTP 429 rate limit / quota) should fall back to Level 3 FAQ synthesis."""
        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc.groq_api_key = ""  # isolate Gemini fallback model test

        mock_model = MagicMock()
        mock_model.generate_content.side_effect = ResourceExhausted("429 Resource has been exhausted (quota limit)")

        svc._client.models.generate_content.side_effect = mock_model.generate_content
        result = svc.generate_chat_response("Pertanyaan user", mock_sources)
        assert "Bahan Baku & Asal Kayu" in result
        assert "kayu jati dan mahoni pilihan dari Jepara" in result
        assert "database" not in result.lower()

    def test_fallback_level_3_on_both_models_deadline_timeout(self, mock_sources):
        """When both primary and secondary models time out, gracefully degrade to Level 3 synthesis."""
        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc.groq_api_key = ""  # isolate Gemini fallback model test

        mock_model = MagicMock()
        mock_model.generate_content.side_effect = DeadlineExceeded("504 Deadline Exceeded")

        svc._client.models.generate_content.side_effect = mock_model.generate_content
        result = svc.generate_chat_response("Pertanyaan user", mock_sources)
        assert "Bahan Baku & Asal Kayu" in result
        assert "kayu jati dan mahoni pilihan dari Jepara" in result
        assert "database" not in result.lower()

    def test_fallback_rate_limit_response_when_no_sources(self):
        """When LLM fails and no sources retrieved, returns polite rate limit fallback."""
        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc.groq_api_key = ""  # isolate Gemini fallback model test

        mock_model = MagicMock()
        mock_model.generate_content.side_effect = Exception("API completely down")

        svc._client.models.generate_content.side_effect = mock_model.generate_content
        result = svc.generate_chat_response("Pertanyaan user", retrieved_sources=[])
        assert result == FALLBACK_RATE_LIMIT_RESPONSE
