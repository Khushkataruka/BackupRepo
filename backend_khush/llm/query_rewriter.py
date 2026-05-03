"""
PowerMind — Query Rewriter
Uses LLM to rewrite user queries for better retrieval, incorporating chat history.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from config.settings import get_settings
from llm.groq_client import GroqClient

logger = logging.getLogger(__name__)

REWRITE_SYSTEM_PROMPT = """You are a query rewriting assistant for a document retrieval system.
Your job is to rewrite the user's question to be more specific and self-contained,
incorporating any relevant context from the conversation history.

Rules:
1. Make the query standalone (resolve pronouns, references).
2. Keep it concise — one or two sentences max.
3. Preserve the user's original intent.
4. Output ONLY the rewritten query, nothing else."""


class QueryRewriter:
    def __init__(self, groq_client: GroqClient) -> None:
        self.client = groq_client
        cfg = get_settings().query_rewriting
        self.enabled = cfg.enabled
        self.max_history = cfg.max_history_turns

    def rewrite(
        self,
        query: str,
        history: Optional[List[Tuple[str, str]]] = None,
    ) -> str:
        """Rewrite query using conversation history. Returns original on failure."""
        if not self.enabled:
            return query

        if not history:
            return query  # No history → no rewriting needed

        # Build context from recent history — cap to avoid slow LLM calls
        recent = history[-self.max_history:]
        history_text = "\n".join(
            f"User: {q}\nAssistant: {a[:150]}" for q, a in recent
        )
        # Hard cap on history length to prevent 30-40s rewrite latency
        if len(history_text) > 500:
            history_text = history_text[-500:]

        user_prompt = (
            f"Conversation history:\n{history_text}\n\n"
            f"Current question: {query}\n\n"
            f"Rewritten query:"
        )

        try:
            rewritten = self.client.generate(
                system_prompt=REWRITE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=64,
                model="llama-3.1-8b-instant",  # Use fast model for rewriting
            )
            rewritten = rewritten.strip().strip('"').strip("'")
            if rewritten and len(rewritten) > 5:
                logger.info("Query rewritten: '%s' → '%s'", query, rewritten)
                return rewritten
        except Exception as e:
            logger.warning("Query rewriting failed: %s. Using original.", e)

        return query
