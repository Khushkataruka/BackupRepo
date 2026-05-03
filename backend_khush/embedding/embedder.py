"""
PowerMind — Embedder
Wraps sentence-transformers for E5-large-v2 encoding.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import torch
import transformers
from sentence_transformers import SentenceTransformer

from config.settings import get_settings

logger = logging.getLogger(__name__)


class Embedder:
    """Encode texts using intfloat/e5-large-v2 (or configured model)."""

    def __init__(self) -> None:
        cfg = get_settings().embedding
        self.model_name = cfg.model_name
        self.batch_size = cfg.batch_size
        self.max_seq_length = cfg.max_seq_length
        self.normalize = cfg.normalize

        # Device selection
        if cfg.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device

        logger.info("Loading embedding model: %s  (device=%s)", self.model_name, self.device)
        transformers.logging.set_verbosity_error()
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.model.max_seq_length = self.max_seq_length
        self._dim: Optional[int] = None

    @property
    def dimension(self) -> int:
        """Return the embedding dimensionality."""
        if self._dim is None:
            self._dim = self.model.get_sentence_embedding_dimension()
        return self._dim

    def encode_passages(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Encode document passages (prepends 'passage: ' for E5 models)."""
        # E5 models require task-specific prefixes
        prefixed = [f"passage: {t}" for t in texts]
        embeddings = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        logger.info("Encoded %d passages → shape %s", len(texts), embeddings.shape)
        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query (prepends 'query: ' for E5 models)."""
        prefixed = f"query: {query}"
        embedding = self.model.encode(
            [prefixed],
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return embedding[0]

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode multiple queries."""
        prefixed = [f"query: {q}" for q in queries]
        return self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
