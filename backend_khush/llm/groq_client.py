"""
PowerMind — Groq LLM Client
Wraps Groq API with retry logic, model fallback, and structured prompting.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

from groq import Groq, APIError, RateLimitError

from config.settings import get_settings

logger = logging.getLogger(__name__)


class GroqClient:
    """Groq API client with exponential backoff and model fallback."""

    def __init__(self) -> None:
        cfg = get_settings()
        self.api_key = cfg.groq_api_key
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not set. Export it or add to .env")

        self.primary_model = cfg.llm.primary_model
        self.fallback_model = cfg.llm.fallback_model
        self.temperature = cfg.llm.temperature
        self.max_tokens = cfg.llm.max_tokens
        self.retry_attempts = cfg.llm.retry_attempts
        self.retry_delay = cfg.llm.retry_delay
        self.timeout = cfg.llm.timeout

        self.client = Groq(api_key=self.api_key, timeout=self.timeout)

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

        for model_name in models_to_try:
            for attempt in range(1, self.retry_attempts + 1):
                try:
                    logger.debug("Groq request: model=%s attempt=%d", model_name, attempt)
                    response = self.client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temp,
                        max_tokens=tokens,
                    )
                    content = response.choices[0].message.content or ""
                    logger.info("Groq response: model=%s tokens=%d",
                                model_name, response.usage.completion_tokens if response.usage else 0)
                    return content.strip()

                except RateLimitError as e:
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning("Rate limited (model=%s). Waiting %.1fs...", model_name, wait)
                    time.sleep(wait)

                except APIError as e:
                    logger.error("Groq API error (model=%s): %s", model_name, e)
                    if attempt == self.retry_attempts:
                        logger.info("Switching to fallback model...")
                        break
                    time.sleep(self.retry_delay)

        raise RuntimeError("All Groq models failed after retries")

    def generate_with_history(
        self,
        system_prompt: str,
        messages: List[dict],
        model: Optional[str] = None,
    ) -> str:
        """Generate with full message history for multi-turn."""
        model_name = model or self.primary_model
        all_messages = [{"role": "system", "content": system_prompt}] + messages

        for attempt in range(1, self.retry_attempts + 1):
            try:
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=all_messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return (response.choices[0].message.content or "").strip()
            except (RateLimitError, APIError) as e:
                wait = self.retry_delay * (2 ** (attempt - 1))
                logger.warning("Groq error: %s. Retrying in %.1fs...", e, wait)
                time.sleep(wait)

        raise RuntimeError("Groq generation failed after retries")

    def generate_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        """Generate a streaming completion. Yields string chunks."""
        model_name = model or self.primary_model
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens or self.max_tokens

        for attempt in range(1, self.retry_attempts + 1):
            try:
                stream = self.client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temp,
                    max_tokens=tokens,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield delta.content
                return  # success
            except RateLimitError:
                wait = self.retry_delay * (2 ** (attempt - 1))
                logger.warning("Rate limited (stream, model=%s). Waiting %.1fs...", model_name, wait)
                time.sleep(wait)
            except APIError as e:
                logger.error("Groq stream error (model=%s): %s", model_name, e)
                if attempt == self.retry_attempts:
                    raise
                time.sleep(self.retry_delay)

