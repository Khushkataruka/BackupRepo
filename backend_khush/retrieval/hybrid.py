"""
PowerMind — Hybrid Retrieval with RRF Fusion
Combines FAISS (dense) and BM25 (sparse) results via Reciprocal Rank Fusion.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import get_settings
from retrieval.faiss_index import FAISSIndex, DenseSearchResult
from retrieval.bm25_index import BM25Index, SparseSearchResult

logger = logging.getLogger(__name__)


@dataclass
class HybridResult:
    chunk_id: str
    rrf_score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rank: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    # Keywords that signal a financial/numerical extraction query
    _NUMERIC_TRIGGERS = {
        "revenue", "ebitda", "pbt", "pat", "profit", "loss", "margin", "cr", "crore",
        "mn", "million", "billion", "lakh", "₹", "rs", "%", "percent", "percentage",
        "growth", "fy", "h1", "h2", "q1", "q2", "q3", "q4", "cagr", "yoy",
        "consolidated", "standalone", "turnover", "income", "expenditure",
        "balance", "debt", "equity", "cash", "dividend", "eps", "pe",
        "extract", "exact", "figure", "value", "number", "table"
    }

    def __init__(self, faiss_index: FAISSIndex, bm25_index: BM25Index) -> None:
        cfg = get_settings().retrieval.hybrid
        self.faiss_index = faiss_index
        self.bm25_index = bm25_index
        self.rrf_k = cfg.rrf_k
        self.top_k = cfg.top_k

    def _is_numerical_query(self, query_text: str) -> bool:
        """Return True if the query is asking for financial/numerical data."""
        tokens = set(query_text.lower().split())
        return bool(tokens & self._NUMERIC_TRIGGERS)

    def search(self, query_embedding, query_text: str,
               top_k: Optional[int] = None) -> List[HybridResult]:
        k = top_k or self.top_k

        # Detect if this is a numerical/financial query → boost BM25
        is_numeric = self._is_numerical_query(query_text)
        bm25_boost = 3.0 if is_numeric else 1.0
        if is_numeric:
            logger.info("Numerical query detected — boosting BM25 weight by %.1fx", bm25_boost)

        # Dense search
        dense_results = self.faiss_index.search(query_embedding)
        # Sparse search
        sparse_results = self.bm25_index.search(query_text)

        # RRF fusion with optional BM25 boost
        rrf_scores: Dict[str, float] = defaultdict(float)
        dense_map: Dict[str, DenseSearchResult] = {}
        sparse_map: Dict[str, SparseSearchResult] = {}

        for r in dense_results:
            rrf_scores[r.chunk_id] += 1.0 / (self.rrf_k + r.rank)
            dense_map[r.chunk_id] = r

        for r in sparse_results:
            rrf_scores[r.chunk_id] += bm25_boost / (self.rrf_k + r.rank)
            sparse_map[r.chunk_id] = r

        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:k]

        results = []
        for rank, cid in enumerate(sorted_ids, 1):
            dr = dense_map.get(cid)
            sr = sparse_map.get(cid)
            results.append(HybridResult(
                chunk_id=cid,
                rrf_score=rrf_scores[cid],
                dense_score=dr.score if dr else None,
                sparse_score=sr.score if sr else None,
                dense_rank=dr.rank if dr else None,
                sparse_rank=sr.rank if sr else None,
                rank=rank,
                metadata=dr.metadata if dr else (sr.metadata if sr else {}),
            ))

        logger.info("Hybrid search: %d dense + %d sparse → %d fused results",
                     len(dense_results), len(sparse_results), len(results))
        return results
