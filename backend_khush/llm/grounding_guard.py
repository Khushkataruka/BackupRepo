"""
PowerMind — Grounding Guard
Post-generation check to verify answer is grounded in provided context.
"""

from __future__ import annotations

import logging
import re
from typing import List, Set

from config.settings import get_settings

logger = logging.getLogger(__name__)


def _extract_keywords(text: str, min_len: int = 3) -> Set[str]:
    """Extract meaningful keywords from text."""
    words = re.findall(r'[a-zA-Z]+', text.lower())
    # Filter stopwords and short words
    stopwords = {
        'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all',
        'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has',
        'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see',
        'way', 'who', 'did', 'get', 'let', 'say', 'she', 'too',
        'use', 'this', 'that', 'with', 'have', 'from', 'they',
        'been', 'will', 'more', 'when', 'what', 'than', 'them',
        'some', 'into', 'could', 'would', 'there', 'their', 'which',
        'about', 'other', 'were', 'also', 'does', 'just', 'much',
    }
    return {w for w in words if len(w) >= min_len and w not in stopwords}


class GroundingGuard:
    """Checks if LLM output is grounded in the retrieved context."""

    def __init__(self) -> None:
        cfg = get_settings().grounding
        self.min_overlap = cfg.min_keyword_overlap
        self.enabled = cfg.enabled

    def check(self, answer: str, context: str) -> dict:
        """
        Check grounding of answer against context.

        Returns dict with:
            - is_grounded: bool
            - overlap_ratio: float
            - ungrounded_claims: List[str]
        """
        if not self.enabled:
            return {"is_grounded": True, "overlap_ratio": 1.0, "ungrounded_claims": []}

        answer_kw = _extract_keywords(answer)
        context_kw = _extract_keywords(context)

        if not answer_kw:
            return {"is_grounded": True, "overlap_ratio": 1.0, "ungrounded_claims": []}

        overlap = answer_kw & context_kw
        ratio = len(overlap) / len(answer_kw)

        # Find keywords in answer NOT in context (potential hallucination markers)
        ungrounded = answer_kw - context_kw
        # Filter out very common words that might not be in context
        significant_ungrounded = [w for w in ungrounded if len(w) > 4]

        is_grounded = ratio >= self.min_overlap

        result = {
            "is_grounded": is_grounded,
            "overlap_ratio": round(ratio, 4),
            "ungrounded_claims": significant_ungrounded[:10],
        }

        if not is_grounded:
            logger.warning(
                "Grounding check FAILED: overlap=%.2f%% (min=%.2f%%), ungrounded=%s",
                ratio * 100, self.min_overlap * 100, significant_ungrounded[:5],
            )
        else:
            logger.debug("Grounding check passed: overlap=%.2f%%", ratio * 100)

        return result
