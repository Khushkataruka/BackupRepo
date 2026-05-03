"""
PowerMind — API Schemas
Pydantic models for request/response validation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    session_id: Optional[str] = Field(None, description="Session ID for multi-turn")
    debug: bool = Field(False, description="Enable debug output")


class IngestRequest(BaseModel):
    paths: List[str] = Field(..., min_length=1, description="PDF file or directory paths")
    force: bool = Field(False, description="Force re-indexing")


# ---------------------------------------------------------------------------
# Response Models
# ---------------------------------------------------------------------------

class CitationResponse(BaseModel):
    page: int
    chunk_id: Optional[str] = None
    text_snippet: str = ""
    images: List[str] = []


class EvidenceSnippet(BaseModel):
    page: int
    document_id: str
    text: str
    score: float
    images: List[str] = []


class QueryResponse(BaseModel):
    answer: str
    confidence_level: str         # HIGH | MEDIUM | LOW
    confidence_score: float
    citations: List[CitationResponse] = []
    evidence_snippets: List[EvidenceSnippet] = []
    follow_up_question: Optional[str] = None
    session_id: Optional[str] = None
    debug: Optional[Dict[str, Any]] = None


class IngestResponse(BaseModel):
    documents: int
    total_pages: int
    child_chunks: int
    parent_chunks: int
    embedding_dim: int
    status: str


class SessionResponse(BaseModel):
    session_id: str
    turns: List[Dict[str, Any]]
    created_at: str
    updated_at: str


class SessionSummary(BaseModel):
    session_id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str


class SessionListResponse(BaseModel):
    sessions: List[SessionSummary]


class HealthResponse(BaseModel):
    status: str = "ok"
    indexed: bool = False
    version: str = "1.0.0"
