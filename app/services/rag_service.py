
import time
import urllib.parse
import re
from typing import List, Dict, Any

from app.config import get_settings
from app.schemas.chat import ChatRequest, ChatResponse, SourceDocument, WhatsAppAction
from app.services.product_service import product_service
from app.core.prompts import (
    ACKNOWLEDGMENT_RESPONSE,
    FOLLOWUP_GREETING_RESPONSE,
    GREETING_RESPONSE,
    OUT_OF_SCOPE_RESPONSE,
    PRICE_UNAVAILABLE_RESPONSE,
    build_contextual_oos_fallback,
    build_price_fallback,
    format_oos_prompt,
    format_price_prompt,
    format_rag_prompt,
)
from app.services.cache_service import faq_cache
from app.services.guardrail_service import guardrail_service
from app.services.intent_classifier import svm_classifier
from app.services.vector_store import vector_store
from app.services.gemini_service import gemini_service

settings = get_settings()


# Pola nominal yang dianggap sebagai harga eksplisit di FAQ.
PRICE_PATTERN = re.compile(
    r"\brp\.?\s*\d|\b\d+(?:[.,]\d+)?\s*(?:juta|jt|ribu)\b",
    re.IGNORECASE
)

PRICE_VALUE_PATTERN = re.compile(
    r"\brp\.?\s*(\d[\d.,]*)(?:\s*(juta|jt|ribu))?|\b(\d+(?:[.,]\d+)?)\s*(juta|jt|ribu)\b",
    re.IGNORECASE,
)


def _extract_price_amounts(text: str) -> set[int]:
    """Extract normalized rupiah integer amounts from text for anti-hallucination checks."""
    amounts: set[int] = set()
    for match in PRICE_VALUE_PATTERN.finditer(text or ""):
        raw_num = (match.group(1) or match.group(3) or "").strip(".,")
        unit = (match.group(2) or match.group(4) or "").lower()
        if not raw_num:
            continue
        try:
            if unit in ("juta", "jt"):
                amounts.add(int(round(float(raw_num.replace(",", ".")) * 1_000_000)))
            elif unit == "ribu":
                amounts.add(int(round(float(raw_num.replace(",", ".")) * 1_000)))
            else:
                cleaned = re.sub(r",00$", "", raw_num)
                digits = re.sub(r"[.,]", "", cleaned)
                if digits:
                    amounts.add(int(digits))
        except ValueError:
            continue
    return amounts


def contains_unverified_price_nominal(
    reply: str,
    verified_docs: List[Dict[str, Any]],
) -> bool:
    """Return True if reply mentions any rupiah/price nominal not backed by verified_docs."""
    if not verified_docs:
        return bool(PRICE_PATTERN.search(reply or ""))

    reply_amounts = _extract_price_amounts(reply)
    if not reply_amounts:
        return False

    allowed_amounts: set[int] = set()
    for doc in verified_docs:
        allowed_amounts.update(_extract_price_amounts(get_document_content(doc)))

    return not reply_amounts.issubset(allowed_amounts)


def _detect_products_in_text(lower_text: str) -> List[str]:
    """Detect all product keys mentioned in lower_text, removing overlapping terms."""
    detected = [
        term
        for term, config in PRODUCT_CONFIG.items()
        if any(alias in lower_text for alias in config["aliases"])
    ]
    if "set kamar tidur" in detected:
        detected = [term for term in detected if term != "tempat tidur"]
    return detected


# Nama produk dan variasi penyebutannya.
# Setiap produk dicari secara terpisah agar harga tidak tertukar.
PRODUCT_CONFIG = {
    "lemari": {
        "label": "lemari kayu jati",
        "aliases": ("lemari",),
    },
    "kitchen set": {
        "label": "kitchen set kayu jati",
        "aliases": ("kitchen set", "kitchenset"),
    },
    "meja": {
        "label": "meja",
        "aliases": ("meja",),
    },
    "gazebo": {
        "label": "gazebo",
        "aliases": ("gazebo",),
    },
    "pintu gebyok": {
        "label": "pintu gebyok",
        "aliases": ("pintu gebyok", "pintu gebyok ukir", "gebyok"),
    },
    "kursi": {
        "label": "kursi",
        "aliases": ("kursi",),
    },
    "set kamar tidur": {
        "label": "set kamar tidur",
        "aliases": ("set kamar tidur", "set kamar"),
    },
    "tempat tidur": {
        "label": "tempat tidur",
        "aliases": ("tempat tidur", "ranjang"),
    },
}


def rerank_sources(
    query: str,
    sources: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Re-rank retrieved FAQs using semantic score and keyword overlap."""

    stopwords = {
        "apa", "apakah", "bagaimana", "berapa", "siapa", "dimana",
        "dan", "atau", "yang", "di", "ke", "dari", "untuk", "dengan",
        "ini", "itu", "saya", "kami", "bisa", "kah", "hingga", "sampai",
        "nya", "oleh", "agar", "pada", "harga", "biaya", "nominal",
        "rupiah"
    }

    def tokenize(text: str) -> set:
        words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return {word for word in words if word not in stopwords}

    query_tokens = tokenize(query)

    def ranking_score(doc: Dict[str, Any]) -> float:
        question_tokens = tokenize(doc.get("pertanyaan", ""))
        topic_tokens = tokenize(doc.get("topik", ""))

        if query_tokens:
            question_match = (
                len(query_tokens & question_tokens) / len(query_tokens)
            )
            topic_match = (
                len(query_tokens & topic_tokens) / len(query_tokens)
            )
        else:
            question_match = 0.0
            topic_match = 0.0

        semantic_score = doc.get("score", 0.0)

        return semantic_score + (0.25 * question_match) + (0.05 * topic_match)

    return sorted(sources, key=ranking_score, reverse=True)


def get_document_content(doc: Dict[str, Any]) -> str:
    """Combine FAQ fields for product and price matching."""

    return " ".join((
        doc.get("topik", ""),
        doc.get("pertanyaan", ""),
        doc.get("jawaban", ""),
    )).lower()


def document_matches_product(
    doc: Dict[str, Any],
    product_term: str
) -> bool:
    """Check whether an FAQ actually refers to the requested product."""

    config = PRODUCT_CONFIG.get(product_term)

    if not config:
        return False

    content = get_document_content(doc)

    return any(
        alias in content
        for alias in config["aliases"]
    )


def find_product_price_documents(
    product_term: str
) -> List[Dict[str, Any]]:
    """
    Retrieve price information separately for one product.

    A document is accepted only when:
    - Its similarity score meets the configured threshold.
    - Its content mentions the requested product.
    - Its content contains an explicit price nominal.
    """

    config = PRODUCT_CONFIG[product_term]
    search_queries = [
        f"{product_term} harga",
        f"harga {product_term}",
    ]

    collected_docs = {}

    for search_query in search_queries:
        retrieved_docs = vector_store.search(
            search_query,
            top_k=settings.similarity_top_k
        )

        for doc in retrieved_docs:
            doc_id = doc.get("id_faq")

            if not doc_id:
                continue

            score = doc.get("score", 0.0)

            if score < settings.similarity_threshold:
                continue

            if not document_matches_product(doc, product_term):
                continue

            content = get_document_content(doc)

            if not PRICE_PATTERN.search(content):
                continue

            if (
                doc_id not in collected_docs
                or score > collected_docs[doc_id].get("score", 0.0)
            ):
                collected_docs[doc_id] = doc

    return rerank_sources(
        f"harga {config['label']}",
        list(collected_docs.values())
    )


def build_whatsapp_action(
    query: str,
    recommended: bool = True
) -> WhatsAppAction:
    """Build the official WhatsApp action."""

    wa_url = None
    phone = settings.owner_whatsapp_number if recommended else None

    if recommended and settings.owner_whatsapp_number:
        encoded_text = urllib.parse.quote(
            f"Halo {settings.owner_name}, saya ingin menanyakan: '{query}'."
        )

        wa_url = (
            f"https://wa.me/{settings.owner_whatsapp_number}"
            f"?text={encoded_text}"
        )

    return WhatsAppAction(
        recommended=recommended,
        phone=phone,
        url=wa_url
    )


def build_source_documents(
    documents: List[Dict[str, Any]]
) -> List[SourceDocument]:
    """Convert FAQ documents into API source objects."""

    source_docs = []
    seen_ids = set()

    for doc in documents:
        doc_id = doc.get("id_faq")

        if not doc_id or doc_id in seen_ids:
            continue

        seen_ids.add(doc_id)

        source_docs.append(
            SourceDocument(
                id_faq=doc_id,
                topik=doc["topik"],
                score=doc["score"]
            )
        )

    return source_docs


class RAGService:
    """
    Core RAG Pipeline Coordinator:
    - Step 1: Local Cache Lookup
    - Step 2: Intent Classification & Guardrail Filtering
    - Step 3: ChromaDB Semantic Knowledge Retrieval
    - Step 4: Grounded LLM Response Generation
    - Step 5: WhatsApp Owner Action Link Construction
    """

    def process_chat(self, req: ChatRequest) -> ChatResponse:
        start_time = time.perf_counter()
        query = req.message.strip()
        lower_query = query.lower()
        history_dicts = [
            {"role": m.role, "content": m.content}
            for m in req.history[-6:]
        ]
        products = []

        # Step 1: Local Cache Lookup
        cached_result = faq_cache.get(query, history=history_dicts)

        if cached_result:
            latency_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            return ChatResponse(
                reply=cached_result["reply"],
                intent=cached_result["intent"],
                is_out_of_scope=cached_result["is_out_of_scope"],
                sources=cached_result["sources"],
                products=cached_result.get("products", []),
                whatsapp_action=WhatsAppAction(
                    **cached_result["whatsapp_action"]
                ),
                cached=True,
                latency_ms=latency_ms
            )

        # Step 2: Guardrail & Intent Classification

        # 2a. Greeting detection
        if guardrail_service.is_greeting(query):
            greeting_reply = (
                FOLLOWUP_GREETING_RESPONSE if history_dicts else GREETING_RESPONSE
            )
            response_data = {
                "reply": greeting_reply,
                "intent": "greeting",
                "is_out_of_scope": False,
                "sources": [],
                "whatsapp_action": {
                    "recommended": False,
                    "phone": None,
                    "url": None
                }
            }

            faq_cache.set(query, response_data, history=history_dicts)

            latency_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            return ChatResponse(
                reply=greeting_reply,
                intent="greeting",
                is_out_of_scope=False,
                sources=[],
                whatsapp_action=WhatsAppAction(
                    **response_data["whatsapp_action"]
                ),
                cached=False,
                latency_ms=latency_ms
            )

        # 2a-bis. Polite acknowledgment mid-session
        if history_dicts and guardrail_service.is_acknowledgment(query):
            ack_intent = guardrail_service.infer_history_intent(history_dicts)
            response_data = {
                "reply": ACKNOWLEDGMENT_RESPONSE,
                "intent": ack_intent,
                "is_out_of_scope": False,
                "sources": [],
                "whatsapp_action": {
                    "recommended": False,
                    "phone": None,
                    "url": None
                }
            }

            faq_cache.set(query, response_data, history=history_dicts)

            latency_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            return ChatResponse(
                reply=ACKNOWLEDGMENT_RESPONSE,
                intent=ack_intent,
                is_out_of_scope=False,
                sources=[],
                whatsapp_action=WhatsAppAction(
                    **response_data["whatsapp_action"]
                ),
                cached=False,
                latency_ms=latency_ms
            )

        # 2b. Contact questions
        if guardrail_service.is_contact_question(query):
            reply = (
                f"Nomor WhatsApp {settings.owner_name} adalah "
                f"{settings.owner_whatsapp_number}. "
                "Silakan hubungi beliau untuk konsultasi produk, "
                "harga, atau pemesanan."
            )

            whatsapp_action = build_whatsapp_action(
                query,
                recommended=True
            )

            response_data = {
                "reply": reply,
                "intent": "tanya_produk",
                "is_out_of_scope": False,
                "sources": [],
                "whatsapp_action": whatsapp_action.model_dump()
            }

            faq_cache.set(query, response_data, history=history_dicts)

            latency_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            return ChatResponse(
                reply=reply,
                intent="tanya_produk",
                is_out_of_scope=False,
                sources=[],
                whatsapp_action=whatsapp_action,
                cached=False,
                latency_ms=latency_ms
            )

        # 2c. Hard out-of-scope protection
        is_hard_oos = False
        is_contextual_followup = False

        if guardrail_service.is_hard_out_of_scope(query):
            intent = "out_of_scope"
            is_out_of_scope = True
            is_hard_oos = True

        # 2d. Installment detection
        elif guardrail_service.is_tabung_question(query):
            intent = "sistem_tabung"
            is_out_of_scope = False

        # 2e. ML Intent Classification
        else:
            try:
                predicted_intent, confidence = svm_classifier.predict(query)

                if confidence >= settings.intent_confidence_threshold:
                    intent = predicted_intent
                    is_out_of_scope = (intent == "out_of_scope")
                else:
                    intent, is_out_of_scope = (
                        guardrail_service.classify_intent(query)
                    )

            except Exception:
                intent, is_out_of_scope = (
                    guardrail_service.classify_intent(query)
                )

        # Treat ambiguous/clarification follow-ups in an active session as in-scope
        # unless the query explicitly matches hard out-of-scope topics.
        if is_out_of_scope and not is_hard_oos and history_dicts:
            is_out_of_scope = False
            is_contextual_followup = True
            intent = guardrail_service.infer_history_intent(history_dicts)

        # 2f. Handle ALL out-of-scope questions before retrieval.
        # Both hard and first-turn soft out-of-scope stop here with contextual refusal.
        if is_out_of_scope:
            fallback_oos = build_contextual_oos_fallback(
                query,
                has_history=bool(history_dicts)
            )
            oos_prompt = format_oos_prompt(
                query,
                has_history=bool(history_dicts)
            )
            oos_reply = gemini_service.generate_oos_response(
                prompt=oos_prompt,
                fallback_reply=fallback_oos
            )
            if "meubel le' koyo" not in oos_reply.lower() or len(oos_reply.strip()) < 20:
                oos_reply = fallback_oos

            response_data = {
                "reply": oos_reply,
                "intent": "out_of_scope",
                "is_out_of_scope": True,
                "sources": [],
                "whatsapp_action": {
                    "recommended": False,
                    "phone": None,
                    "url": None
                }
            }

            faq_cache.set(query, response_data, history=history_dicts)

            latency_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            return ChatResponse(
                reply=response_data["reply"],
                intent="out_of_scope",
                is_out_of_scope=True,
                sources=[],
                whatsapp_action=WhatsAppAction(
                    **response_data["whatsapp_action"]
                ),
                cached=False,
                latency_ms=latency_ms
            )

        # Product recommendations run only for in-scope product intents.
        if intent == "tanya_produk":
            products = product_service.recommend(query)

        # Step 3: Detect price questions
        is_price_query = any(
            phrase in lower_query
            for phrase in (
                "harga",
                "hargo",
                "biaya",
                "nominal",
                "berapa rupiah",
                "berapa duit",
            )
        )

        if is_price_query:
            # Detect every product mentioned in the question; if omitted mid-session,
            # resolve from the most recent message in history that named a product.
            query_products = _detect_products_in_text(lower_query)
            custom_context_text = lower_query

            if not query_products and history_dicts:
                for msg in reversed(history_dicts):
                    hist_lower = msg.get("content", "").lower()
                    hist_products = _detect_products_in_text(hist_lower)
                    if hist_products:
                        query_products = hist_products
                        custom_context_text = f"{hist_lower} {lower_query}"
                        break

            # If the customer asks for a price but does not mention
            # a product even in recent history, ask naturally without guessing.
            if not query_products:
                reply = build_price_fallback(
                    [],
                    is_custom_query=False,
                    has_history=bool(history_dicts),
                )

                whatsapp_action = build_whatsapp_action(
                    query,
                    recommended=False
                )

                response_data = {
                    "reply": reply,
                    "intent": intent,
                    "is_out_of_scope": False,
                    "sources": [],
                    "whatsapp_action": whatsapp_action.model_dump()
                }

                faq_cache.set(query, response_data, history=history_dicts)

                latency_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                return ChatResponse(
                    reply=reply,
                    intent=intent,
                    is_out_of_scope=False,
                    sources=[],
                    whatsapp_action=whatsapp_action,
                    cached=False,
                    latency_ms=latency_ms
                )

            # Retrieve price information separately for each product.
            product_results = {}
            all_price_documents = {}

            for product_term in query_products:
                matching_docs = find_product_price_documents(
                    product_term
                )

                if matching_docs:
                    product_results[product_term] = matching_docs[0]

                    for doc in matching_docs:
                        all_price_documents[doc["id_faq"]] = doc

            product_price_findings = [
                {
                    "term": product_term,
                    "label": PRODUCT_CONFIG[product_term]["label"],
                    "doc": product_results.get(product_term),
                }
                for product_term in query_products
            ]

            has_unavailable_price = any(
                item["doc"] is None
                for item in product_price_findings
            )

            is_custom_query = (
                intent == "custom_order"
                or any(
                    kw in custom_context_text
                    for kw in ("custom", "nempa", "plafon", "pesanan khusus", "ukuran sendiri")
                )
            )

            extra_context_parts = []
            if has_unavailable_price and is_custom_query:
                for doc in vector_store.search(custom_context_text, top_k=2):
                    if doc.get("score", 0.0) >= settings.similarity_threshold:
                        if not PRICE_PATTERN.search(get_document_content(doc)):
                            extra_context_parts.append(
                                f"[{doc['id_faq']} - {doc['topik']}] {doc['jawaban']}"
                            )
            extra_context = "\n".join(extra_context_parts)

            fallback_price_reply = build_price_fallback(
                product_price_findings,
                is_custom_query=is_custom_query,
                has_history=bool(history_dicts),
            )

            price_prompt = format_price_prompt(
                user_query=query,
                product_price_findings=product_price_findings,
                extra_context=extra_context,
                intent=intent,
                chat_history=history_dicts,
            )

            reply = gemini_service.generate_price_response(
                prompt=price_prompt,
                fallback_reply=fallback_price_reply,
            )

            verified_price_docs = list(all_price_documents.values())
            if contains_unverified_price_nominal(reply, verified_price_docs):
                reply = fallback_price_reply

            whatsapp_action = build_whatsapp_action(
                query,
                recommended=(has_unavailable_price or is_custom_query)
            )

            source_docs = build_source_documents(verified_price_docs)

            response_data = {
                "reply": reply,
                "intent": intent,
                "is_out_of_scope": False,
                "sources": source_docs,
                "products": products,
                "whatsapp_action": whatsapp_action.model_dump()
            }

            faq_cache.set(query, response_data, history=history_dicts)

            latency_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            return ChatResponse(
                reply=reply,
                intent=intent,
                is_out_of_scope=False,
                sources=source_docs,
                products=products,
                whatsapp_action=whatsapp_action,
                cached=False,
                latency_ms=latency_ms
            )

        # Step 4: Normal Knowledge Retrieval for non-price questions
        retrieval_query = query
        if is_contextual_followup and history_dicts:
            last_user_msg = next(
                (
                    msg.get("content", "").strip()
                    for msg in reversed(history_dicts)
                    if msg.get("role") == "user" and msg.get("content", "").strip()
                ),
                "",
            )
            if last_user_msg:
                retrieval_query = f"{last_user_msg} {query}"

        retrieved_raw = vector_store.search(
            retrieval_query,
            top_k=settings.similarity_top_k
        )

        filtered_sources = [
            doc for doc in retrieved_raw
            if doc.get("score", 0.0) >= settings.similarity_threshold
        ]

        filtered_sources = rerank_sources(
            retrieval_query,
            filtered_sources
        )

        # Assemble context
        context_parts = []
        source_docs: List[SourceDocument] = []

        for doc in filtered_sources:
            context_parts.append(
                f"[Dokumen {doc['id_faq']} - {doc['topik']}]\n"
                f"Pertanyaan: {doc['pertanyaan']}\n"
                f"Jawaban: {doc['jawaban']}"
            )

            source_docs.append(
                SourceDocument(
                    id_faq=doc["id_faq"],
                    topik=doc["topik"],
                    score=doc["score"]
                )
            )

        context_str = "\n\n".join(context_parts)

        # Step 5: Prompt Construction & LLM Generation
        prompt = format_rag_prompt(
            query,
            context_str,
            intent=intent,
            chat_history=history_dicts
        )

        reply = gemini_service.generate_chat_response(
            prompt=prompt,
            retrieved_sources=filtered_sources,
            chat_history=history_dicts,
            intent=intent,
            user_query=query,
            is_contextual_followup=is_contextual_followup,
        )

        # Step 6: WhatsApp Action Link
        recommend_wa = (
            intent in ["custom_order", "sistem_tabung"]
            or guardrail_service.is_contact_question(query)
            or any(
                word in lower_query
                for word in (
                    "pesan", "order", "beli", "dp",
                    "survey", "harga", "hargo"
                )
            )
        )

        whatsapp_action = build_whatsapp_action(
            query,
            recommended=recommend_wa
        )

        latency_ms = int(
            (time.perf_counter() - start_time) * 1000
        )

        # Cache result
        faq_cache.set(query, {
            "reply": reply,
            "intent": intent,
            "is_out_of_scope": False,
            "sources": source_docs,
            "products": products,
            "whatsapp_action": whatsapp_action.model_dump()
        }, history=history_dicts)

        return ChatResponse(
            reply=reply,
            intent=intent,
            is_out_of_scope=False,
            sources=source_docs,
            products=products,
            whatsapp_action=whatsapp_action,
            cached=False,
            latency_ms=latency_ms
        )


# Singleton instance
rag_service = RAGService()
