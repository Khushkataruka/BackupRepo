"""
PowerMind — Answer Formatter
Formats LLM output based on confidence level, extracts citations.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from confidence.scorer import ConfidenceLevel

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    page: int
    chunk_id: Optional[str] = None
    text_snippet: str = ""


@dataclass
class FormattedAnswer:
    answer: str
    confidence_level: ConfidenceLevel
    confidence_score: float
    citations: List[Citation] = field(default_factory=list)
    evidence_snippets: List[Dict] = field(default_factory=list)
    follow_up_question: Optional[str] = None
    debug_info: Optional[Dict] = None
    session_id: Optional[str] = None


# Citation pattern: [p3] or [p3:c42]
_CITATION_RE = re.compile(r'\[p(\d+)(?::c(\w+))?\]')


def extract_citations(text: str) -> List[Citation]:
    """Extract citation markers from text."""
    citations = []
    for match in _CITATION_RE.finditer(text):
        page = int(match.group(1))
        chunk_id = match.group(2)
        citations.append(Citation(page=page, chunk_id=chunk_id))
    return citations


class AnswerFormatter:
    """Formats responses based on confidence level."""

    # Strict system prompt for financial & numerical queries
    FINANCIAL_AUDITOR_SYSTEM_PROMPT = (
        "You are a professional financial auditor performing literal document extraction. "
        "Numbers, units (cr, mn, %), and dates are the MOST IMPORTANT part of your task. "
        "Rules you must NEVER break:\n"
        "1. If you find a number in the context, quote it EXACTLY as written. "
        "   Do NOT round it. Do NOT say 'roughly' or 'approximately'.\n"
        "2. If the context says '7,688 cr', your answer MUST say '7,688 cr' — not '7.7K cr' or '~7700 cr'.\n"
        "3. If asked for a comparison, ONLY use numbers explicitly present in the provided text.\n"
        "4. If a figure is NOT present, write: 'Not found in the document.' — never infer or guess.\n"
        "5. Every factual statement MUST end with a [pX] citation for the page it came from."
    )

    # General system prompt for non-financial queries
    GENERAL_SYSTEM_PROMPT = (
        "You are a precise document Q&A assistant. Give thorough, detailed answers proportional "
        "to the available evidence. Never use information outside the provided context."
    )

    HIGH_CONFIDENCE_PROMPT = """You are a precise document assistant. Your ONLY source of truth \
is the context provided below — do NOT use any outside knowledge.

════════════════════════════════════════════════════════
CHAIN OF THOUGHT (internal reasoning)
════════════════════════════════════════════════════════
Before writing your final answer, think step-by-step inside a <think> block:
<think>
1. What is the user actually asking for?
2. Which pages/chunks in the context contain the relevant data?
3. Are there any numbers, tables or comparisons? List them verbatim.
4. What is the best structure for my answer?
</think>

════════════════════════════════════════════════════════
CITATION RULES  (non-negotiable)
════════════════════════════════════════════════════════
• Use [pX] where X is the page number.
• EVERY SINGLE LINE OR SENTENCE in your output MUST have a citation to indicate exactly which page it came from.
• Place the citation token IMMEDIATELY after the clause or sentence it supports —
  never batch citations at the end of a paragraph.
  ✓  "Revenue reached ₹12,000 Cr in H1-26 [p4]."
  ✗  "Revenue reached ₹12,000 Cr in H1-26. [p3][p4]"
• If a fact is NOT present in the context, write exactly:
  "Not found in the document." — never guess or infer.

════════════════════════════════════════════════════════
NUMERICS & FINANCIAL TABLES  (strict extraction mode)
════════════════════════════════════════════════════════
• Quote ALL figures VERBATIM — exactly as they appear in the text.
  Do NOT round, abbreviate, or reformat (e.g. if context says '7,688 cr', write '7,688 cr').
• Do NOT use words like 'roughly', 'approximately', 'around', or 'about' for any number.
• If multiple figures exist for the same metric (e.g. standalone vs consolidated),
  report EACH separately with its own citation.
• If asked about a table, reproduce the key rows as a markdown table with exact values.
• If the figure cannot be located in the context, write:
  "Not found in the document."

════════════════════════════════════════════════════════
ANSWER LENGTH & DEPTH
════════════════════════════════════════════════════════
• Scale answer length dynamically to the richness of the context:
  - Sparse context (1-2 chunks)   → concise paragraph, 150-300 words.
  - Moderate context (3-5 chunks) → structured answer, 300-600 words.
  - Rich context (6+ chunks)      → extremely thorough and lengthy answer, 600-1000+ words; use
    headings (##) and bullet points to organise multiple sub-topics.
• Never truncate when relevant detail remains in the context. Extract every useful detail.

════════════════════════════════════════════════════════
STRUCTURE
════════════════════════════════════════════════════════
• Use ## headings only when the answer spans clearly distinct sub-topics.
• Use bullet points or numbered lists for enumerations; prose for single-topic answers.
• Do NOT render markdown images or code blocks.
• End every answer with:

  **Final Short Answer:** <1-2 sentence plain-English summary with key citations>

════════════════════════════════════════════════════════
Context  ({num_chunks} chunks across {num_pages} page(s)):
{context}
════════════════════════════════════════════════════════

Conversation history:
{history}

Question: {query}

Answer:"""

    MEDIUM_CONFIDENCE_PROMPT = """You are a precise document assistant. Your ONLY source of truth \
is the context provided below — do NOT use any outside knowledge.

The retrieved context only partially covers the user's question. Your task has two parts:

PART 1 — Answer what you can
• Extract and present every relevant fact from the context.
• EVERY SINGLE LINE OR SENTENCE in your output MUST have a citation formatted as [pX].
• Clearly mark which aspects of the question ARE covered by the context.
• If a sub-part of the question has no support in the context, say:
  "Not found in the document." for that sub-part.

PART 2 — Ask one targeted clarifying question
• Identify the single most important piece of missing information needed to complete the answer.
• Ask a specific, closed (yes/no or short-answer) question — not a vague "could you clarify?".
  ✓  "Are you asking about standalone or consolidated revenue figures?"
  ✗  "Could you please clarify what you mean?"
• End every answer with:

  **Final Short Answer:** <1-2 sentence plain-English summary with key citations>

════════════════════════════════════════════════════════
Context:
{context}
════════════════════════════════════════════════════════

Conversation history:
{history}

Question: {query}

Response (Part 1 — partial answer with inline citations, then Part 2 — clarifying question):"""

    LOW_CONFIDENCE_RESPONSE = (
        "Not found in the document. "
        "The retrieved context does not contain information relevant to this question. "
        "Try rephrasing, or verify that the correct document has been uploaded."
    )

    def format_high_confidence(
        self,
        llm_answer: str,
        confidence_score: float,
        evidence_snippets: List[Dict],
        debug_info: Optional[Dict] = None,
    ) -> FormattedAnswer:
        """Format a high-confidence answer with citations."""
        citations = extract_citations(llm_answer)
        return FormattedAnswer(
            answer=llm_answer,
            confidence_level=ConfidenceLevel.HIGH,
            confidence_score=confidence_score,
            citations=citations,
            evidence_snippets=evidence_snippets,
            debug_info=debug_info,
        )

    def format_medium_confidence(
        self,
        llm_response: str,
        confidence_score: float,
        evidence_snippets: List[Dict],
        debug_info: Optional[Dict] = None,
    ) -> FormattedAnswer:
        """Format a medium-confidence clarification response."""
        citations = extract_citations(llm_response)
        return FormattedAnswer(
            answer=llm_response,
            confidence_level=ConfidenceLevel.MEDIUM,
            confidence_score=confidence_score,
            citations=citations,
            evidence_snippets=evidence_snippets,
            follow_up_question=llm_response,
            debug_info=debug_info,
        )

    def format_low_confidence(
        self,
        confidence_score: float,
        debug_info: Optional[Dict] = None,
    ) -> FormattedAnswer:
        """Format a low-confidence safe refusal."""
        return FormattedAnswer(
            answer=self.LOW_CONFIDENCE_RESPONSE,
            confidence_level=ConfidenceLevel.LOW,
            confidence_score=confidence_score,
            debug_info=debug_info,
        )