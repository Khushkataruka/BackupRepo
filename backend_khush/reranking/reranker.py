"""
PowerMind — Cross-Encoder Reranker
Reranks retrieved chunks using cross-encoder/ms-marco-MiniLM-L-6-v2.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import transformers
from sentence_transformers import CrossEncoder

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    chunk_id: str
    reranker_score: float
    rank: int
    original_rank: int


class Reranker:
    def __init__(self) -> None:
        cfg = get_settings().reranking
        self.top_k = cfg.top_k
        self.batch_size = cfg.batch_size

        if cfg.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = cfg.device

        logger.info("Loading reranker: %s (device=%s)", cfg.model_name, device)
        transformers.logging.set_verbosity_error()
        self.model = CrossEncoder(cfg.model_name, device=device)

    def rerank(self, query: str, chunk_ids: List[str],
               chunk_texts: List[str], top_k: Optional[int] = None) -> List[RerankResult]:
        """Rerank chunks by cross-encoder relevance to query."""
        if not chunk_ids:
            return []

        k = top_k or self.top_k
        pairs: List[Tuple[str, str]] = [(query, text) for text in chunk_texts]

        scores = self.model.predict(pairs, batch_size=self.batch_size)

        # Sort by score descending
        scored = list(zip(chunk_ids, scores, range(1, len(chunk_ids) + 1)))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for new_rank, (cid, score, orig_rank) in enumerate(scored[:k], 1):
            results.append(RerankResult(
                chunk_id=cid,
                reranker_score=float(score),
                rank=new_rank,
                original_rank=orig_rank,
            ))

        logger.info("Reranked %d → top %d  (best=%.4f)",
                     len(chunk_ids), len(results),
                     results[0].reranker_score if results else 0.0)
        return results
