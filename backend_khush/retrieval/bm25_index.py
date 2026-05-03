"""
PowerMind — BM25 Sparse Index
Sparse lexical search using BM25Okapi.
"""

from __future__ import annotations

import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from config.settings import get_settings

logger = logging.getLogger(__name__)


def _simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [t for t in text.split() if len(t) > 1]


@dataclass
class SparseSearchResult:
    chunk_id: str
    score: float
    rank: int
    metadata: Dict[str, Any]


class BM25Index:
    def __init__(self) -> None:
        cfg = get_settings().retrieval.bm25
        self.top_k = cfg.top_k
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: List[str] = []
        self.chunk_metadata: List[Dict[str, Any]] = []

    def build(self, texts: List[str], chunk_ids: List[str],
              chunk_metadata: Optional[List[Dict[str, Any]]] = None) -> None:
        tokenized = [_simple_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)
        self.chunk_ids = chunk_ids
        self.chunk_metadata = chunk_metadata or [{} for _ in chunk_ids]
        logger.info("Built BM25 index: %d documents", len(chunk_ids))

    def search(self, query: str, top_k: Optional[int] = None) -> List[SparseSearchResult]:
        if self.bm25 is None:
            return []
        k = top_k or self.top_k
        tokens = _simple_tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = scores.argsort()[::-1][:k]
        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                continue
            results.append(SparseSearchResult(
                chunk_id=self.chunk_ids[idx], score=float(scores[idx]),
                rank=rank + 1, metadata=self.chunk_metadata[idx],
            ))
        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "bm25.pkl", "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunk_ids": self.chunk_ids,
                         "chunk_metadata": self.chunk_metadata}, f)
        logger.info("BM25 index saved to %s", directory)

    def load(self, directory: str | Path) -> None:
        directory = Path(directory)
        with open(directory / "bm25.pkl", "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunk_ids = data["chunk_ids"]
            self.chunk_metadata = data["chunk_metadata"]
        logger.info("BM25 index loaded: %d documents", len(self.chunk_ids))
