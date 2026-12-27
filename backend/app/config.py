from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass(frozen=True)
class AppConfig:
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    gemini_api_key: str
    gemini_embed_model: str
    gemini_llm_model: str
    embedding_dim: int
    cohere_api_key: str
    cohere_rerank_model: str
    chunk_size_tokens: int
    chunk_overlap_ratio: float
    retrieval_top_k: int
    mmr_top_k: int
    mmr_lambda: float
    rerank_top_n: int
    min_rerank_score: float
    max_ingest_bytes: int
    cors_origins: list[str]


def get_config() -> AppConfig:
    raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    return AppConfig(
        qdrant_url=os.getenv("QDRANT_URL", "").strip().rstrip("/"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "minirag_chunks").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip(),
        gemini_llm_model=os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite").strip(),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "768")),
        cohere_api_key=os.getenv("COHERE_API_KEY", "").strip(),
        cohere_rerank_model=os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5").strip(),
        chunk_size_tokens=int(os.getenv("CHUNK_SIZE_TOKENS", "900")),
        chunk_overlap_ratio=float(os.getenv("CHUNK_OVERLAP_RATIO", "0.12")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "12")),
        mmr_top_k=int(os.getenv("MMR_TOP_K", "8")),
        mmr_lambda=float(os.getenv("MMR_LAMBDA", "0.7")),
        rerank_top_n=int(os.getenv("RERANK_TOP_N", "4")),
        min_rerank_score=float(os.getenv("MIN_RERANK_SCORE", "0.15")),
        max_ingest_bytes=int(os.getenv("MAX_INGEST_BYTES", "512000")),
        cors_origins=origins,
    )


def get_missing_env(config: AppConfig) -> list[str]:
    checks = {
        "QDRANT_URL": config.qdrant_url,
        "QDRANT_API_KEY": config.qdrant_api_key,
        "GEMINI_API_KEY": config.gemini_api_key,
        "COHERE_API_KEY": config.cohere_api_key,
    }
    return [name for name, val in checks.items() if not val]
