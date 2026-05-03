"""
PowerMind — FAISS Dense Index
Dense vector search using FAISS inner-product index.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from config.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class DenseSearchResult:
    chunk_id: str
    score: float
    rank: int
    metadata: Dict[str, Any]


class FAISSIndex:
    def __init__(self) -> None:
        cfg = get_settings().retrieval.faiss
        self.top_k = cfg.top_k
        self.index: Optional[faiss.Index] = None
        self.chunk_ids: List[str] = []
        self.chunk_metadata: List[Dict[str, Any]] = []

    def build(self, embeddings: np.ndarray, chunk_ids: List[str],
              chunk_metadata: Optional[List[Dict[str, Any]]] = None) -> None:
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))
        self.chunk_ids = chunk_ids
        self.chunk_metadata = chunk_metadata or [{} for _ in chunk_ids]
        logger.info("Built FAISS index: %d vectors, dim=%d", self.index.ntotal, dim)

    def search(self, query_embedding: np.ndarray, top_k: Optional[int] = None) -> List[DenseSearchResult]:
        if self.index is None or self.index.ntotal == 0:
            return []
        k = min(top_k or self.top_k, self.index.ntotal)
        query = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, k)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            results.append(DenseSearchResult(
                chunk_id=self.chunk_ids[idx], score=float(score),
                rank=rank + 1, metadata=self.chunk_metadata[idx],
            ))
        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(directory / "faiss.index"))
        with open(directory / "faiss_meta.pkl", "wb") as f:
            pickle.dump({"chunk_ids": self.chunk_ids, "chunk_metadata": self.chunk_metadata}, f)
        logger.info("FAISS index saved to %s", directory)

    def load(self, directory: str | Path) -> None:
        directory = Path(directory)
        self.index = faiss.read_index(str(directory / "faiss.index"))
        with open(directory / "faiss_meta.pkl", "rb") as f:
            meta = pickle.load(f)
            self.chunk_ids = meta["chunk_ids"]
            self.chunk_metadata = meta["chunk_metadata"]
        logger.info("FAISS index loaded: %d vectors", self.index.ntotal)
