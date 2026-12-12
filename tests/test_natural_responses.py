import pytest

from app.services.guardrail_service import guardrail_service


class TestGreetingAndHistoryHelpers:
    @pytest.mark.parametrize(
        "text",
        [
            "halo",
            "haloo",
            "haloooo!",
            "haiii kak",
            "hello min",
            "assalamu'alaikum",
            "assalamualaikum wr wb",
            "permisi",
            "permisi kak",
            "punten mas",
            "selamat pagi mbak",
            "pagi min",
            "p",
            "tes",
        ],
    )
    def test_flexible_greeting_variations_detected(self, text):
        assert guardrail_service.is_greeting(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            "halo mau tanya harga lemari jati",
            "permisi kak bisa pesan kitchen set custom?",
            "assalamualaikum apakah ada sistem tabung?",
            "pagi, lokasi toko dimana ya?",
        ],
    )
    def test_greeting_with_actual_question_not_intercepted_as_greeting_only(self, text):
        assert guardrail_service.is_greeting(text) is False

    @pytest.mark.parametrize(
        "text",
        ["makasih", "terima kasih banyak", "oke siap", "ok kak", "baik", "sip", "paham"],
    )
    def test_polite_acknowledgments_detected(self, text):
        assert guardrail_service.is_acknowledgment(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            "oke berapa harga lemari?",
            "siap, kalau kirim ke bungo bisa?",
            "apa maksudnya ini",
        ],
    )
    def test_questions_not_treated_as_acknowledgment(self, text):
        assert guardrail_service.is_acknowledgment(text) is False

    def test_infer_history_intent_inherits_latest_in_scope_intent(self):
        history_custom = [
            {"role": "user", "content": "berapa harga lemari custom"},
            {"role": "assistant", "content": "Untuk lemari custom tergantung ukuran."},
        ]
        assert guardrail_service.infer_history_intent(history_custom) == "custom_order"

        history_tabung = [
            {"role": "user", "content": "bisa nyicil pakai sistem tabung?"},
            {"role": "assistant", "content": "Bisa, tanpa bunga dan denda."},
        ]
        assert guardrail_service.infer_history_intent(history_tabung) == "sistem_tabung"

        assert guardrail_service.infer_history_intent([]) == "tanya_produk"


class TestNaturalPromptBuilders:
    def test_contextual_oos_fallback_acknowledges_topic_and_store_name(self):
        from app.core.prompts import build_contextual_oos_fallback, extract_oos_topic

        assert extract_oos_topic("Siapa presiden Indonesia saat ini?").lower() == "presiden indonesia saat ini"
        reply = build_contextual_oos_fallback("Siapa presiden Indonesia saat ini?")
        assert "presiden indonesia saat ini" in reply.lower()
        assert "Meubel Le' Koyo" in reply
        assert "mohon maaf" in reply.lower()

    def test_oos_prompt_enforces_contextual_refusal_without_answering(self):
        from app.core.prompts import format_oos_prompt

        prompt = format_oos_prompt("Siapa presiden Indonesia saat ini?", has_history=True)
        assert "Siapa presiden Indonesia saat ini?" in prompt
        assert "Meubel Le' Koyo" in prompt
        assert "JANGAN menjawab" in prompt

    def test_price_fallback_adapts_for_custom_order_without_rigid_header(self):
        from app.core.prompts import build_price_fallback

        findings = [{"term": "lemari", "label": "lemari kayu jati", "doc": None}]
        reply = build_price_fallback(findings, is_custom_query=True, has_history=True)
        assert "Berikut informasi harga produk yang ditanyakan" not in reply
        assert "custom" in reply.lower()
        assert "Pak Nanang Suryadi" in reply
        assert "WhatsApp" in reply

    def test_price_prompt_strictly_separates_verified_and_missing_prices(self):
        from app.core.prompts import format_price_prompt

        findings = [
            {
                "term": "gazebo",
                "label": "gazebo",
                "doc": {
                    "id_faq": "FAQ-11",
                    "topik": "Gazebo & Pendopo Jati",
                    "jawaban": "Gazebo ukuran 2 x 3 meter berkisar Rp 33.000.000 - Rp 37.000.000.",
                },
            },
            {"term": "lemari", "label": "lemari kayu jati", "doc": None},
        ]
        prompt = format_price_prompt(
            user_query="berapa harga gazebo sama lemari custom?",
            product_price_findings=findings,
            extra_context="[FAQ-08] Lemari custom diukur dulu.",
            intent="custom_order",
            chat_history=[{"role": "user", "content": "haloo"}],
        )
        assert "Rp 33.000.000" in prompt
        assert "BELUM TERSEDIA" in prompt
        assert "JANGAN menyebutkan angka" in prompt
        assert "JANGAN mengulang salam" in prompt

    def test_format_rag_prompt_forbids_repeating_greeting_mid_session(self):
        from app.core.prompts import format_rag_prompt

        prompt = format_rag_prompt(
            user_query="apa maksudnya ini",
            retrieved_context="[Dokumen FAQ-08] Lemari plafon diukur di lokasi.",
            intent="custom_order",
            chat_history=[
                {"role": "user", "content": "berapa harga lemari custom"},
                {"role": "assistant", "content": "Untuk lemari custom belum ada harga pasti."},
            ],
        )
        assert "JANGAN mengulang salam" in prompt
        assert "apa maksudnya ini" in prompt


class TestGeminiResilientHelpers:
    def test_generate_oos_response_uses_primary_llm_when_available(self):
        from unittest.mock import MagicMock
        from app.services.gemini_service import GeminiService

        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc.groq_api_key = ""

        mock_resp = MagicMock()
        mock_resp.text = "Mohon maaf Mas/Mbak, soal presiden Indonesia saya tidak mengetahuinya. Saya asisten Meubel Le' Koyo."
        svc._client.models.generate_content.return_value = mock_resp

        reply = svc.generate_oos_response(
            prompt="Tolak sopan pertanyaan presiden",
            fallback_reply="Fallback kontekstual OOS",
        )
        assert "presiden Indonesia" in reply
        assert "Meubel Le' Koyo" in reply

    def test_generate_oos_response_falls_back_to_groq_then_contextual_fallback(self):
        from unittest.mock import MagicMock, patch
        from app.services.gemini_service import GeminiService

        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc._client.models.generate_content.side_effect = RuntimeError("429 quota exceeded")
        svc.groq_api_key = "gsk_test"

        with patch.object(svc, "_call_groq", return_value="Mohon maaf Mas/Mbak, dari Groq soal presiden di luar Meubel Le' Koyo."):
            reply_groq = svc.generate_oos_response(
                prompt="Tolak sopan",
                fallback_reply="Fallback kontekstual OOS",
            )
        assert "dari Groq" in reply_groq

        # Now Groq also fails -> must return deterministic contextual fallback
        with patch.object(svc, "_call_groq", side_effect=RuntimeError("groq down")):
            reply_fallback = svc.generate_oos_response(
                prompt="Tolak sopan",
                fallback_reply="Fallback kontekstual OOS",
            )
        assert reply_fallback == "Fallback kontekstual OOS"

    def test_generate_price_response_returns_fallback_when_all_llms_fail(self):
        from unittest.mock import MagicMock
        from app.services.gemini_service import GeminiService

        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc._client.models.generate_content.side_effect = RuntimeError("timeout")
        svc.groq_api_key = ""

        reply = svc.generate_price_response(
            prompt="Susun jawaban harga",
            fallback_reply="Fallback harga natural",
        )
        assert reply == "Fallback harga natural"


class TestNaturalSessionEndToEnd:
    def test_four_turn_session_greeting_price_followup_and_contextual_oos(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services.cache_service import faq_cache
        from app.services.gemini_service import gemini_service
        from app.services.product_service import product_service

        faq_cache.clear()
        client = TestClient(app)
        history = []

        with (
            patch.object(product_service, "recommend", return_value=[]),
            patch.object(
                gemini_service,
                "generate_price_response",
                return_value=(
                    "Untuk lemari custom, belum ada nominal harga pasti di info kami karena "
                    "disesuaikan ukuran dan desainnya, Mas/Mbak. Langsung chat Pak Nanang Suryadi "
                    "di WhatsApp supaya dibantu hitung estimasinya ya."
                ),
            ),
            patch.object(
                gemini_service,
                "generate_chat_response",
                return_value=(
                    "Maksudnya, karena lemari custom dibuat dari nol sesuai ukuran ruangan Mas/Mbak, "
                    "harganya baru bisa dipastikan setelah ukuran dan modelnya jelas lewat Pak Nanang Suryadi."
                ),
            ) as mock_chat_llm,
            patch.object(
                gemini_service,
                "generate_oos_response",
                return_value=(
                    "Mohon maaf Mas/Mbak, terkait presiden Indonesia saat ini saya tidak dapat "
                    "memberitahukannya. Saya asisten virtual khusus Meubel Le' Koyo (Jambi) "
                    "untuk info furnitur kayu jati & mahoni. Ada perabot yang bisa saya bantu?"
                ),
            ),
        ):
            # Turn 1: casual elongated greeting
            r1 = client.post(
                "/api/v1/chat",
                json={"message": "haloo", "history": history, "session_id": "natural-e2e-1"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["intent"] == "greeting"
            assert d1["is_out_of_scope"] is False
            assert "Meubel Le' Koyo" in d1["reply"]
            history.extend([{"role": "user", "content": "haloo"}, {"role": "assistant", "content": d1["reply"]}])

            # Turn 2: custom price query
            r2 = client.post(
                "/api/v1/chat",
                json={"message": "berapa harga lemari custom", "history": history, "session_id": "natural-e2e-1"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["is_out_of_scope"] is False
            assert d2["sources"] == []
            assert d2["whatsapp_action"]["recommended"] is True
            assert "Berikut informasi harga produk yang ditanyakan" not in d2["reply"]
            history.extend([
                {"role": "user", "content": "berapa harga lemari custom"},
                {"role": "assistant", "content": d2["reply"]},
            ])

            # Turn 3: ambiguous clarification follow-up ("apa maksudnya ini")
            r3 = client.post(
                "/api/v1/chat",
                json={"message": "apa maksudnya ini", "history": history, "session_id": "natural-e2e-1"},
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["is_out_of_scope"] is False
            assert d3["intent"] != "out_of_scope"
            assert mock_chat_llm.call_count == 1
            assert "lemari custom" in d3["reply"].lower()
            history.extend([
                {"role": "user", "content": "apa maksudnya ini"},
                {"role": "assistant", "content": d3["reply"]},
            ])

            # Turn 4: hard out-of-scope mid-session MUST still be rejected contextually
            r4 = client.post(
                "/api/v1/chat",
                json={"message": "siapa presiden indonesia saat ini", "history": history, "session_id": "natural-e2e-1"},
            )
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["is_out_of_scope"] is True
            assert d4["intent"] == "out_of_scope"
            assert d4["sources"] == []
            assert d4["whatsapp_action"]["recommended"] is False
            assert "presiden" in d4["reply"].lower()
            assert "Meubel Le' Koyo" in d4["reply"]

    def test_price_post_check_rejects_hallucinated_nominal_from_llm(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services.cache_service import faq_cache
        from app.services.gemini_service import gemini_service
        from app.services.product_service import product_service

        faq_cache.clear()
        client = TestClient(app)

        with (
            patch.object(product_service, "recommend", return_value=[]),
            patch.object(
                gemini_service,
                "generate_price_response",
                return_value="Harga lemari custom jati biasanya sekitar Rp 7.500.000, Mas/Mbak.",
            ) as mock_price_llm,
        ):
            res = client.post(
                "/api/v1/chat",
                json={"message": "berapa harga lemari custom?", "history": [], "session_id": "price-guard-1"},
            )

        assert mock_price_llm.call_count == 1
        assert res.status_code == 200
        data = res.json()
        assert "7.500.000" not in data["reply"]
        assert "Pak Nanang Suryadi" in data["reply"]
        assert data["sources"] == []
        assert data["whatsapp_action"]["recommended"] is True

    def test_contains_unverified_price_nominal_allows_verified_and_blocks_fabricated(self):
        from app.services.rag_service import contains_unverified_price_nominal

        verified = [
            {
                "id_faq": "FAQ-11",
                "topik": "Gazebo",
                "pertanyaan": "Berapa harga gazebo?",
                "jawaban": "Gazebo berkisar Rp 33.000.000 - Rp 37.000.000 (acuan Rp 35 juta).",
            }
        ]
        assert contains_unverified_price_nominal(
            "Untuk gazebo jati kisarannya Rp 33.000.000 - Rp 37.000.000, Mas/Mbak.",
            verified,
        ) is False
        assert contains_unverified_price_nominal(
            "Untuk lemari custom sekitar Rp 7.500.000 ya Mas/Mbak.",
            [],
        ) is True
        assert contains_unverified_price_nominal(
            "Gazebo sekitar Rp 33.000.000 dan lemari sekitar 6 juta.",
            verified,
        ) is True

    def test_followup_price_query_resolves_product_from_recent_history(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services.cache_service import faq_cache
        from app.services.gemini_service import gemini_service
        from app.services.product_service import product_service

        faq_cache.clear()
        client = TestClient(app)
        history = [
            {"role": "user", "content": "Bisa pesan lemari custom plafon?"},
            {"role": "assistant", "content": "Bisa Mas/Mbak, tim kami akan ukur lokasi dulu."},
        ]

        with (
            patch.object(product_service, "recommend", return_value=[]),
            patch.object(
                gemini_service,
                "generate_price_response",
                side_effect=lambda prompt, fallback_reply: fallback_reply,
            ),
        ):
            res = client.post(
                "/api/v1/chat",
                json={"message": "harganya berapa?", "history": history, "session_id": "price-hist-1"},
            )

        assert res.status_code == 200
        data = res.json()
        assert "lemari" in data["reply"].lower()
        assert data["whatsapp_action"]["recommended"] is True

    def test_mid_session_greeting_and_acknowledgment_do_not_repeat_full_intro(self):
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services.cache_service import faq_cache

        faq_cache.clear()
        client = TestClient(app)
        history = [
            {"role": "user", "content": "haloo"},
            {"role": "assistant", "content": "Halo Mas/Mbak! Selamat datang di Meubel Le' Koyo (Jambi)."},
        ]

        res_greet = client.post(
            "/api/v1/chat",
            json={"message": "haloo", "history": history, "session_id": "mid-greet-1"},
        )
        assert res_greet.status_code == 200
        assert "Selamat datang" not in res_greet.json()["reply"]

        res_ack = client.post(
            "/api/v1/chat",
            json={"message": "makasih kak", "history": history, "session_id": "mid-greet-1"},
        )
        assert res_ack.status_code == 200
        assert res_ack.json()["is_out_of_scope"] is False
        assert "Selamat datang" not in res_ack.json()["reply"]


class TestNaturalLevel3FallbackAndPerModelCooldown:
    def test_natural_faq_fallback_removes_robotic_jargon_and_unverified_claims(self):
        from app.core.prompts import build_natural_faq_fallback

        top_source = {
            "id_faq": "FAQ-01",
            "topik": "Bahan Baku & Asal Kayu",
            "jawaban": "Meubel Le' Koyo secara eksklusif menggunakan kayu jati dan mahoni asli dari Jepara.",
        }
        reply = build_natural_faq_fallback(
            top_source=top_source,
            user_query="Bahan kayu apa yang dipakai?",
            intent="tanya_produk",
            chat_history=[],
            is_contextual_followup=False,
        )
        lower = reply.lower()
        assert "database" not in lower
        assert "konsultasi gratis" not in lower
        assert "kayu jati dan mahoni asli dari jepara" in lower

    def test_natural_faq_fallback_bridges_followup_and_varies_across_turns(self):
        from app.core.prompts import build_natural_faq_fallback

        top_source = {
            "id_faq": "FAQ-08",
            "topik": "Lemari Plafon Custom",
            "jawaban": "Tim kami akan datang mengukur lokasi dan berkoordinasi dengan tukang di Jepara.",
        }
        history_turn1 = [
            {"role": "user", "content": "Bisa bikin lemari custom?"},
            {"role": "assistant", "content": "Bisa Mas/Mbak."},
        ]
        history_turn2 = history_turn1 + [
            {"role": "user", "content": "Berapa lama?"},
            {"role": "assistant", "content": "Sekitar 30-45 hari kerja."},
        ]

        followup_reply = build_natural_faq_fallback(
            top_source=top_source,
            user_query="apa maksudnya ini",
            intent="custom_order",
            chat_history=history_turn1,
            is_contextual_followup=True,
        )
        assert "Halo!" not in followup_reply
        assert "Pak Nanang Suryadi" in followup_reply
        assert "mengukur lokasi" in followup_reply

        r_a = build_natural_faq_fallback(
            top_source=top_source,
            user_query="Bisa pesan lemari plafon?",
            intent="custom_order",
            chat_history=history_turn1,
            is_contextual_followup=False,
        )
        r_b = build_natural_faq_fallback(
            top_source=top_source,
            user_query="Bagaimana proses ukur lokasi?",
            intent="custom_order",
            chat_history=history_turn2,
            is_contextual_followup=False,
        )
        # Opening line rotates deterministically instead of repeating verbatim every turn
        assert r_a.splitlines()[0] != r_b.splitlines()[0]

    def test_no_source_fallback_mid_session_omits_greeting_and_system_jargon(self):
        from app.core.prompts import build_no_source_fallback

        reply_mid = build_no_source_fallback(has_history=True)
        assert not reply_mid.startswith("Halo")
        assert "banyak permintaan" not in reply_mid.lower()
        assert "Pak Nanang Suryadi" in reply_mid

    def test_per_model_cooldown_still_allows_fallback_gemini_when_primary_hits_429(self):
        from unittest.mock import MagicMock
        from app.services.gemini_service import GeminiService

        svc = GeminiService()
        svc._client_initialized = True
        svc._client = MagicMock()
        svc.model_name = "gemini-3.5-flash-lite"
        svc.fallback_model_name = "gemini-3.1-flash-lite"
        svc.groq_api_key = ""

        called_models = []

        def fake_generate(model, **kwargs):
            called_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("429 RESOURCE_EXHAUSTED quota limit")
            resp = MagicMock()
            resp.text = "Balasan dari fallback Gemini 3.1 Flash Lite."
            return resp

        svc._client.models.generate_content.side_effect = fake_generate

        # First call: primary hits 429 -> falls back to 3.1-flash-lite
        r1 = svc.generate_chat_response("Tes 1", retrieved_sources=[])
        assert r1 == "Balasan dari fallback Gemini 3.1 Flash Lite."
        assert called_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

        # Second call during cooldown: skips primary immediately, goes straight to 3.1-flash-lite
        called_models.clear()
        r2 = svc.generate_chat_response("Tes 2", retrieved_sources=[])
        assert r2 == "Balasan dari fallback Gemini 3.1 Flash Lite."
        assert called_models == ["gemini-3.1-flash-lite"]

    def test_config_defaults_use_active_gemini_flash_lite_models(self):
        from app.config import Settings

        defaults = Settings(_env_file=None)
        assert defaults.gemini_model == "gemini-3.5-flash-lite"
        assert defaults.gemini_fallback_model == "gemini-3.1-flash-lite"



