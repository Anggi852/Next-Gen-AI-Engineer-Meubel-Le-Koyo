from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache
import os

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000
    environment: str = "development"
    log_level: str = "info"

    # Internal auth (optional shared secret between Express and FastAPI)
    internal_api_key: str = Field(default="", validation_alias="INTERNAL_API_KEY")

    # Gemini LLM (Level 1 Primary)
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-3.1-flash-lite"
    gemini_timeout_seconds: float = 2.5
    gemini_fallback_timeout_seconds: float = 1.0

    # Groq LLM (Level 2 Secondary Fallback)
    groq_api_key: str = Field(default="", validation_alias="GROQ_API_KEY")
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = 1.0

    # Total budget for the whole LLM fallback chain. Must stay below the
    # 5000 ms API SLA once retrieval time is added.
    llm_total_budget_seconds: float = 4.0

    # Intent Classifier & Routing
    intent_model_type: str = "svm"
    intent_confidence_threshold: float = 0.50

    # ChromaDB & RAG
    chroma_persist_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "chroma_db")
    collection_name: str = "meubel_faq_kb"
    embedding_model: str = "models/embedding-001"
    similarity_top_k: int = 5
    similarity_threshold: float = 0.35

    # Product recommendations
    neon_database_url: str = Field(default="", validation_alias="NEON_DATABASE_URL")
    product_query_timeout_seconds: float = Field(default=2.5, validation_alias="PRODUCT_QUERY_TIMEOUT_SECONDS")
    product_cache_ttl_seconds: int = Field(default=60, validation_alias="PRODUCT_CACHE_TTL_SECONDS")
    product_recommendation_limit: int = Field(default=3, validation_alias="PRODUCT_RECOMMENDATION_LIMIT")

    # Business Contacts
    owner_whatsapp_number: str = "6281234567890"
    owner_name: str = "Pak Nanang Suryadi"
    umkm_name: str = "Meubel Le' Koyo"
    umkm_location: str = "Jambi"

@lru_cache()
def get_settings() -> Settings:
    # ponytail: cache settings instance across requests
    return Settings()
