"""
PowerMind — Gemini LLM Client
Wraps Gemini API with retry logic, model fallback, and structured prompting.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import google.generativeai as genai
from google.generativeai.types import generation_types

from config.settings import get_settings

logger = logging.getLogger(__name__)


class GeminiClient:
    """Gemini API client with exponential backoff."""

    def __init__(self) -> None:
        cfg = get_settings()
        self.api_key = cfg.gemini_api_key
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not set. Export it or add to .env")

        genai.configure(api_key=self.api_key)

        # Defaulting to Gemini 1.5 Flash instead of whatever is in primary_model
        # because the user requested to use gemini-flash.
        self.primary_model = "gemini-2.5-flash"
        self.fallback_model = "gemini-2.5-pro"
        
        self.temperature = cfg.llm.temperature
        self.max_tokens = cfg.llm.max_tokens
        self.retry_attempts = cfg.llm.retry_attempts
        self.retry_delay = cfg.llm.retry_delay

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a completion with retry and fallback logic."""
        models_to_try = [model or self.primary_model, self.fallback_model]
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens or self.max_tokens

        generation_config = genai.types.GenerationConfig(
            temperature=temp,
            max_output_tokens=tokens,
        )

        for model_name in models_to_try:
            for attempt in range(1, self.retry_attempts + 1):
                try:
                    logger.debug("Gemini request: model=%s attempt=%d", model_name, attempt)
                    
                    gemini_model = genai.GenerativeModel(
                        model_name=model_name,
                        system_instruction=system_prompt,
                        generation_config=generation_config
                    )
                    
                    response = gemini_model.generate_content(user_prompt)
                    content = response.text or ""
                    
                    logger.info("Gemini response: model=%s", model_name)
                    return content.strip()

                except Exception as e:
                    # Google API errors
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    if "429" in str(e):
                        logger.warning("Rate limited (model=%s). Waiting %.1fs...", model_name, wait)
                    else:
                        logger.error("Gemini API error (model=%s): %s", model_name, e)
                    
                    if attempt == self.retry_attempts:
                        logger.info("Switching to fallback model...")
                        break
                    time.sleep(wait)

        raise RuntimeError("All Gemini models failed after retries")

    def generate_with_history(
        self,
        system_prompt: str,
        messages: List[dict],
        model: Optional[str] = None,
    ) -> str:
        """Generate with full message history for multi-turn."""
        model_name = model or self.primary_model
        
        generation_config = genai.types.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )

        for attempt in range(1, self.retry_attempts + 1):
            try:
                gemini_model = genai.GenerativeModel(
                    model_name=model_name,
                    system_instruction=system_prompt,
                    generation_config=generation_config
                )
                
                # Convert OpenAI style messages to Gemini style history
                # Assuming messages are like: [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
                gemini_history = []
                for msg in messages[:-1]:  # all except last
                    role = "user" if msg["role"] == "user" else "model"
                    gemini_history.append({"role": role, "parts": [msg["content"]]})
                    
                chat = gemini_model.start_chat(history=gemini_history)
                
                # The last message is the user prompt
                last_prompt = messages[-1]["content"] if messages else ""
                
                response = chat.send_message(last_prompt)
                return (response.text or "").strip()
                
            except Exception as e:
                wait = self.retry_delay * (2 ** (attempt - 1))
                logger.warning("Gemini error: %s. Retrying in %.1fs...", e, wait)
                time.sleep(wait)

        raise RuntimeError("Gemini generation failed after retries")

    def generate_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        """Generate a streaming completion."""
        model_name = model or self.primary_model
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens or self.max_tokens

        generation_config = genai.types.GenerationConfig(
            temperature=temp,
            max_output_tokens=tokens,
        )

        gemini_model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
            generation_config=generation_config
        )

        try:
            response = gemini_model.generate_content(user_prompt, stream=True)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            logger.error("Gemini stream error (model=%s): %s", model_name, e)
            yield f" [Error: {str(e)}]"
