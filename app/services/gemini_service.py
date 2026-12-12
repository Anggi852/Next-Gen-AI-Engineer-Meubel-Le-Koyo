import os
import time
import logging
from typing import Optional, List, Dict, Any
from app.config import get_settings
from app.core.prompts import (
    SYSTEM_PROMPT,
    build_natural_faq_fallback,
    build_no_source_fallback,
)

settings = get_settings()
logger = logging.getLogger("ai_service.gemini")

class GeminiService:
    """
    LLM Client with 3-level automatic fallback mechanism:
    1. Primary: Google Gemini model (gemini-flash-lite-latest)
    2. Fallback Secondary: Groq API (openai/gpt-oss-120b via native httpx)
    3. Grounded Safety Net: Direct Rule-based FAQ synthesis (0 downtime & zero hallucination)
    """
    def __init__(self):
        self.api_key = settings.gemini_api_key
        self.model_name = settings.gemini_model
        self.fallback_model_name = settings.gemini_fallback_model
        self.timeout_seconds = settings.gemini_timeout_seconds
        self.fallback_timeout_seconds = settings.gemini_fallback_timeout_seconds
        self.groq_api_key = settings.groq_api_key
        self.groq_model = settings.groq_model
        self.groq_timeout_seconds = settings.groq_timeout_seconds
        self._client = None
        self._client_initialized = False
        self._model_cooldowns: Dict[str, float] = {}
        self._cooldown_seconds = 60.0
        self._groq_cooldown_seconds = 30.0

    def _is_in_cooldown(self, provider_key: str, now: float) -> bool:
        return now < self._model_cooldowns.get(provider_key, 0.0)

    def _mark_cooldown(self, provider_key: str, now: float, duration: Optional[float] = None) -> None:
        self._model_cooldowns[provider_key] = now + (duration if duration is not None else self._cooldown_seconds)

    def _init_client(self):
        if not self._client_initialized:
            if self.api_key:
                try:
                    from google import genai
                    self._client = genai.Client(api_key=self.api_key)
                    self._client_initialized = True
                    logger.info("Google Gemini client initialized successfully.")
                except Exception as e:
                    logger.warning(f"Failed to configure Gemini client: {e}")
            else:
                logger.warning("GEMINI_API_KEY is not set. Secondary LLM / Rule-based synthesis will be used.")

    def _call_gemini(
        self,
        model_name: str,
        prompt: str,
        system_instruction: str = SYSTEM_PROMPT,
        temperature: float = 0.2,
        max_output_tokens: int = 512,
    ) -> Optional[str]:
        try:
            from google.genai import types
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except ImportError:
            config = {
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        response = self._client.models.generate_content(
            model=model_name,
            contents=prompt[:4000],
            config=config,
        )
        if response and response.text:
            return response.text.strip()
        return None

    def _call_groq(
        self,
        prompt: str,
        system_instruction: str = SYSTEM_PROMPT,
        temperature: float = 0.2,
        max_tokens: int = 1536,
    ) -> Optional[str]:
        """
        Level 2 Fallback: Groq LLM completion via native httpx (OpenAI-compatible).
        """
        if not self.groq_api_key:
            return None
        import httpx
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.groq_model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt[:4000]},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=self.groq_timeout_seconds) as client:
            res = client.post(url, headers=headers, json=payload)
            res.raise_for_status()
            data = res.json()
            choices = data.get("choices", [])
            if choices and "message" in choices[0] and "content" in choices[0]["message"]:
                return choices[0]["message"]["content"].strip()
        return None

    def _run_llm_chain(
        self,
        prompt: str,
        system_instruction: str = SYSTEM_PROMPT,
        temperature: float = 0.2,
        max_output_tokens: int = 512,
    ) -> Optional[str]:
        """
        Runs Level 1 (Gemini Primary) -> Level 2a (Groq) -> Level 2b (Gemini Fallback)
        within llm_total_budget_seconds with independent per-model 429 cooldowns.
        Returns None if all LLM providers are in cooldown, fail, or time out.
        """
        now = time.time()
        deadline = time.monotonic() + settings.llm_total_budget_seconds

        def remaining() -> float:
            return deadline - time.monotonic()

        self._init_client()

        # Level 1: Primary Gemini Model (skipped immediately if this specific model is in cooldown)
        if self._client_initialized and remaining() > 0 and not self._is_in_cooldown(self.model_name, now):
            try:
                text = self._call_gemini(
                    model_name=self.model_name,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                if text:
                    return text
            except Exception as e:
                err_str = str(e).lower()
                if "429" in err_str or "quota" in err_str or "resourceexhausted" in type(e).__name__.lower():
                    self._mark_cooldown(self.model_name, time.time())
                    logger.warning(
                        f"Quota exceeded on Gemini Primary ({self.model_name}). Cooldown activated for {self._cooldown_seconds}s."
                    )
                else:
                    logger.warning(
                        f"Gemini Primary ({self.model_name}) failed: {e}. Attempting Level 2 fallback model."
                    )

        # Level 2a: Secondary Fallback — Groq (skipped if Groq is in cooldown)
        if self.groq_api_key and remaining() > 0 and not self._is_in_cooldown("groq", now):
            try:
                groq_resp = self._call_groq(
                    prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                )
                if groq_resp:
                    return groq_resp
            except Exception as e_groq:
                err_str = str(e_groq).lower()
                if "429" in err_str or "too many requests" in err_str or "rate" in err_str:
                    self._mark_cooldown("groq", time.time(), duration=self._groq_cooldown_seconds)
                logger.warning(f"Groq Fallback ({self.groq_model}) failed: {e_groq}.")

        # Level 2b: Secondary Fallback — Gemini Fallback Model (separate quota bucket from Primary)
        if (
            self._client_initialized
            and self.fallback_model_name
            and self.fallback_model_name != self.model_name
            and remaining() > 0
            and not self._is_in_cooldown(self.fallback_model_name, now)
        ):
            try:
                text = self._call_gemini(
                    model_name=self.fallback_model_name,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                if text:
                    return text
            except Exception as err2:
                err_str = str(err2).lower()
                if "429" in err_str or "quota" in err_str or "resourceexhausted" in type(err2).__name__.lower():
                    self._mark_cooldown(self.fallback_model_name, time.time())
                logger.warning(
                    f"Gemini Fallback ({self.fallback_model_name}) failed: {err2}. Falling back to Level 3."
                )

        return None

    def generate_text_response(
        self,
        prompt: str,
        fallback_reply: str,
        system_instruction: str = SYSTEM_PROMPT,
        temperature: float = 0.25,
        max_output_tokens: int = 384,
    ) -> str:
        """Runs resilient 3-level LLM chain and returns fallback_reply when unavailable."""
        generated = self._run_llm_chain(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        return generated if generated else fallback_reply

    def generate_oos_response(self, prompt: str, fallback_reply: str) -> str:
        """Generates a polite, contextual out-of-scope refusal with adaptive fallback."""
        return self.generate_text_response(
            prompt=prompt,
            fallback_reply=fallback_reply,
            temperature=0.3,
            max_output_tokens=180,
        )

    def generate_price_response(self, prompt: str, fallback_reply: str) -> str:
        """Generates a natural, strictly grounded price response with deterministic fallback."""
        return self.generate_text_response(
            prompt=prompt,
            fallback_reply=fallback_reply,
            temperature=0.2,
            max_output_tokens=320,
        )

    def generate_chat_response(
        self,
        prompt: str,
        retrieved_sources: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
        intent: str = "tanya_produk",
        user_query: str = "",
        is_contextual_followup: bool = False,
    ) -> str:
        """
        Generates completion across 3 resilience levels:
        Level 1: Primary Gemini model with strict timeout & per-model cooldown.
        Level 2: Secondary Groq model or fallback Gemini (separate quota bucket).
        Level 3: Natural deterministic FAQ synthesis (Zero Hallucination, WA-admin tone).
        """
        generated = self._run_llm_chain(
            prompt=prompt,
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=512,
        )
        if generated:
            return generated

        # Level 3 Fallback: Natural deterministic FAQ synthesis (Zero Hallucination)
        if retrieved_sources and len(retrieved_sources) > 0:
            return build_natural_faq_fallback(
                top_source=retrieved_sources[0],
                user_query=user_query,
                intent=intent,
                chat_history=chat_history,
                is_contextual_followup=is_contextual_followup,
            )

        return build_no_source_fallback(has_history=bool(chat_history))

# Singleton instance
gemini_service = GeminiService()
