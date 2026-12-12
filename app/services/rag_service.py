
import time
import urllib.parse
import re
from typing import List, Dict, Any

from app.config import get_settings
from app.schemas.chat import ChatRequest, ChatResponse, SourceDocument, WhatsAppAction
from app.services.product_service import product_service
from app.core.prompts import (
    OUT_OF_SCOPE_RESPONSE,
    GREETING_RESPONSE,
    PRICE_UNAVAILABLE_RESPONSE,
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
            response_data = {
                "reply": GREETING_RESPONSE,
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
                reply=GREETING_RESPONSE,
                intent="greeting",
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
        if guardrail_service.is_hard_out_of_scope(query):
            intent = "out_of_scope"
            is_out_of_scope = True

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

        # 2f. Handle ALL out-of-scope questions before retrieval.
        # Both hard and soft out-of-scope must stop here.
        if is_out_of_scope:
            response_data = {
                "reply": OUT_OF_SCOPE_RESPONSE,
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
            # Detect every product mentioned in the question.
            query_products = [
                term
                for term, config in PRODUCT_CONFIG.items()
                if any(
                    alias in lower_query
                    for alias in config["aliases"]
                )
            ]

            # Remove overlapping product matches.
            if "set kamar tidur" in query_products:
                query_products = [
                    term for term in query_products
                    if term != "tempat tidur"
                ]

            # If the customer asks for a price but does not mention
            # a product, do not guess which product they mean.
            if not query_products:
                reply = (
                    "Boleh diinformasikan produk yang ingin ditanyakan "
                    "harganya, Mas/Mbak? Misalnya lemari, meja, kursi, "
                    "atau kitchen set. Nanti saya bantu cek informasi "
                    "harga yang tersedia."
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

            # Build a separate answer for each requested product.
            reply_parts = []

            for product_term in query_products:
                config = PRODUCT_CONFIG[product_term]
                doc = product_results.get(product_term)

                if doc:
                    reply_parts.append(
                        f"{doc['topik']}:\n{doc['jawaban']}"
                    )
                else:
                    reply_parts.append(
                        f"{config['label'].capitalize()}: "
                        "untuk produk ini, belum menemukan harga pasti "
                        "di FAQ kami. Harga dapat dikonfirmasi "
                        "langsung kepada Pak Nanang Suryadi."
                    )

            reply = (
                "Berikut informasi harga produk yang ditanyakan, "
                "Mas/Mbak:\n\n"
                + "\n\n".join(reply_parts)
            )

            # Recommend WhatsApp if at least one product price
            # is not available in the FAQ.
            has_unavailable_price = any(
                product_term not in product_results
                for product_term in query_products
            )

            if has_unavailable_price:
                reply += (
                    "\n\nUntuk memastikan harga produk yang belum "
                    "tercantum, silakan hubungi Pak Nanang Suryadi "
                    "melalui WhatsApp."
                )

            whatsapp_action = build_whatsapp_action(
                query,
                recommended=has_unavailable_price
            )

            source_docs = build_source_documents(
                list(all_price_documents.values())
            )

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
        retrieved_raw = vector_store.search(
            query,
            top_k=settings.similarity_top_k
        )

        filtered_sources = [
            doc for doc in retrieved_raw
            if doc.get("score", 0.0) >= settings.similarity_threshold
        ]

        filtered_sources = rerank_sources(
            query,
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
            chat_history=history_dicts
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
