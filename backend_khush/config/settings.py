"""
PowerMind — Centralized Settings Loader
Loads config.yaml + environment overrides via Pydantic.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Sub-models  (mirror config.yaml structure)
# ---------------------------------------------------------------------------

class IngestionConfig(BaseModel):
    supported_extensions: List[str] = [".pdf"]
    remove_headers_footers: bool = True
    min_page_chars: int = 50


class ChunkingConfig(BaseModel):
    child_chunk_tokens: int = 300
    parent_chunk_tokens: int = 1200
    chunk_overlap_tokens: int = 50
    sentence_split_pattern: str = r'(?<=[.!?])\s+'


class EmbeddingConfig(BaseModel):
    model_name: str = "intfloat/e5-large-v2"
    batch_size: int = 32
    max_seq_length: int = 256
    normalize: bool = True
    device: str = "cpu"


class FAISSConfig(BaseModel):
    index_type: str = "flatip"
    top_k: int = 20


class BM25Config(BaseModel):
    top_k: int = 20
    tokenizer: str = "simple"


class HybridConfig(BaseModel):
    rrf_k: int = 60
    top_k: int = 15


class RetrievalConfig(BaseModel):
    faiss: FAISSConfig = FAISSConfig()
    bm25: BM25Config = BM25Config()
    hybrid: HybridConfig = HybridConfig()


class RerankingConfig(BaseModel):
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 8
    batch_size: int = 16
    device: str = "cpu"


class ConfidenceWeights(BaseModel):
    dense: float = 0.35
    sparse: float = 0.15
    reranker: float = 0.50


class ConfidenceThresholds(BaseModel):
    t_high: float = 0.65
    t_low: float = 0.30


class ConfidenceNormalization(BaseModel):
    dense_min: float = 0.0
    dense_max: float = 1.0
    sparse_min: float = 0.0
    sparse_max: float = 30.0
    reranker_sigmoid_scale: float = 1.0


class ConfidenceConfig(BaseModel):
    weights: ConfidenceWeights = ConfidenceWeights()
    thresholds: ConfidenceThresholds = ConfidenceThresholds()
    normalization: ConfidenceNormalization = ConfidenceNormalization()


class LLMConfig(BaseModel):
    provider: str = "groq"
    primary_model: str = "llama-3.3-70b-versatile"
    fallback_model: str = "llama3-8b-8192"
    temperature: float = 0.1
    max_tokens: int = 2048
    retry_attempts: int = 3
    retry_delay: float = 1.0
    timeout: int = 30


class QueryRewritingConfig(BaseModel):
    enabled: bool = True
    max_history_turns: int = 3


class GroundingConfig(BaseModel):
    min_keyword_overlap: float = 0.3
    enabled: bool = True


class MemoryConfig(BaseModel):
    max_turns: int = 20
    persistence_dir: str = "./data/sessions"
    entity_tracking: bool = True


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    cors_origins: List[str] = ["*"]


class StorageConfig(BaseModel):
    index_dir: str = "./data/indexes"
    chunks_dir: str = "./data/chunks"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s"
    file: str = "./data/logs/powermind.log"


# ---------------------------------------------------------------------------
# Root settings model
# ---------------------------------------------------------------------------

class Settings(BaseModel):
    """Root configuration for the entire PowerMind pipeline."""

    ingestion: IngestionConfig = IngestionConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranking: RerankingConfig = RerankingConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()
    llm: LLMConfig = LLMConfig()
    query_rewriting: QueryRewritingConfig = QueryRewritingConfig()
    grounding: GroundingConfig = GroundingConfig()
    memory: MemoryConfig = MemoryConfig()
    api: APIConfig = APIConfig()
    storage: StorageConfig = StorageConfig()
    logging: LoggingConfig = LoggingConfig()

    # Environment-only settings
    groq_api_key: Optional[str] = Field(default=None)
    gemini_api_key: Optional[str] = Field(default=None)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Settings":
        """Load settings from a YAML file, with env var overrides."""
        if path is None:
            # Default: look for config.yaml relative to this file
            path = Path(__file__).parent / "config.yaml"
        path = Path(path)

        data: Dict[str, Any] = {}
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

        from dotenv import load_dotenv
        load_dotenv()

        # Inject env vars
        data["groq_api_key"] = os.getenv("GROQ_API_KEY", data.get("groq_api_key"))
        data["gemini_api_key"] = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", data.get("gemini_api_key")))

        return cls(**data)


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_settings(config_path: str | None = None) -> Settings:
    """Return a cached Settings singleton."""
    return Settings.from_yaml(config_path)


def setup_logging(settings: Settings | None = None) -> None:
    """Configure root logger from settings."""
    if settings is None:
        settings = get_settings()

    log_cfg = settings.logging
    log_dir = Path(log_cfg.file).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, log_cfg.level.upper(), logging.INFO),
        format=log_cfg.format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_cfg.file, encoding="utf-8"),
        ],
    )
