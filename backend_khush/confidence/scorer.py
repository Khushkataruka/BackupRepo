"""
PowerMind — 3-Level Confidence Scoring Module

Computes a weighted confidence score from dense, sparse, and reranker signals.
Maps score to one of three decision levels: HIGH, MEDIUM, LOW.

Formula:
    C_final = w_dense * norm(S_dense) + w_sparse * norm(S_sparse) + w_reranker * sigmoid(S_reranker)

Decision:
    C_final >= T_high  →  HIGH   (generate answer with citations)
    T_low <= C < T_high →  MEDIUM (ask clarifying question, show partial context)
    C_final < T_low    →  LOW    (safe refusal — no hallucination)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from config.settings import get_settings

logger = logging.getLogger(__name__)


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class RawScores:
    """Individual raw scores from retrieval stages."""
    dense_scores: List[float] = field(default_factory=list)
    sparse_scores: List[float] = field(default_factory=list)
    reranker_scores: List[float] = field(default_factory=list)


@dataclass
class ConfidenceResult:
    """Output of the confidence scoring module."""
    score: float                              # Final weighted score [0, 1]
    level: ConfidenceLevel                    # HIGH / MEDIUM / LOW
    normalized_dense: float = 0.0
    normalized_sparse: float = 0.0
    normalized_reranker: float = 0.0
    raw_scores: Optional[RawScores] = None
    explanation: str = ""
    thresholds: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _min_max_normalize(value: float, vmin: float, vmax: float) -> float:
    """Clamp and normalize to [0, 1]."""
    if vmax <= vmin:
        return 0.0
    return max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))


def _sigmoid(x: float, scale: float = 1.0) -> float:
    """Sigmoid activation to map reranker scores to [0, 1]."""
    return 1.0 / (1.0 + math.exp(-x * scale))


def _safe_max(values: List[float]) -> float:
    """Max that returns 0.0 for empty lists."""
    return max(values) if values else 0.0


# ---------------------------------------------------------------------------
# Main scorer
# ---------------------------------------------------------------------------

class ConfidenceScorer:
    """
    3-Level Confidence Decision System.

    Collects raw scores from dense, sparse, and reranker retrieval stages,
    normalizes each component, computes a weighted combination, and maps
    the result to a confidence level.
    """

    def __init__(self) -> None:
        cfg = get_settings().confidence
        self.w_dense = cfg.weights.dense
        self.w_sparse = cfg.weights.sparse
        self.w_reranker = cfg.weights.reranker
        self.t_high = cfg.thresholds.t_high
        self.t_low = cfg.thresholds.t_low
        self.norm = cfg.normalization

        # Validate weights sum to ~1
        total = self.w_dense + self.w_sparse + self.w_reranker
        if abs(total - 1.0) > 0.01:
            logger.warning("Confidence weights sum to %.3f (expected 1.0)", total)

    def score(self, raw: RawScores) -> ConfidenceResult:
        """Compute final confidence score and level from raw retrieval scores."""

        # 1) Normalize dense scores (already ~[0,1] for cosine / inner product)
        max_dense = _safe_max(raw.dense_scores)
        norm_dense = _min_max_normalize(
            max_dense, self.norm.dense_min, self.norm.dense_max
        )

        # 2) Normalize sparse (BM25) scores
        max_sparse = _safe_max(raw.sparse_scores)
        norm_sparse = _min_max_normalize(
            max_sparse, self.norm.sparse_min, self.norm.sparse_max
        )

        # 3) Normalize reranker scores via sigmoid
        max_reranker = _safe_max(raw.reranker_scores)
        norm_reranker = _sigmoid(max_reranker, self.norm.reranker_sigmoid_scale)

        # 4) Weighted combination
        c_final = (
            self.w_dense * norm_dense
            + self.w_sparse * norm_sparse
            + self.w_reranker * norm_reranker
        )
        c_final = max(0.0, min(1.0, c_final))

        # 5) Map to confidence level
        if c_final >= self.t_high:
            level = ConfidenceLevel.HIGH
        elif c_final >= self.t_low:
            level = ConfidenceLevel.MEDIUM
        else:
            level = ConfidenceLevel.LOW

        # 6) Build explanation
        explanation = (
            f"dense={max_dense:.4f}→{norm_dense:.4f} (w={self.w_dense}) | "
            f"sparse={max_sparse:.4f}→{norm_sparse:.4f} (w={self.w_sparse}) | "
            f"reranker={max_reranker:.4f}→{norm_reranker:.4f} (w={self.w_reranker}) | "
            f"final={c_final:.4f} → {level.value}"
        )

        logger.info("Confidence: %s", explanation)

        return ConfidenceResult(
            score=c_final,
            level=level,
            normalized_dense=norm_dense,
            normalized_sparse=norm_sparse,
            normalized_reranker=norm_reranker,
            raw_scores=raw,
            explanation=explanation,
            thresholds={"t_high": self.t_high, "t_low": self.t_low},
        )
