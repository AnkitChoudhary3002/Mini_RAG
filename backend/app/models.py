from __future__ import annotations

from pydantic import BaseModel, Field


class ChunkRecord(BaseModel):
    id: str
    text: str
    source: str
    title: str
    position: int
    total_chunks: int
    char_start: int
    char_end: int
    content_hash: str


class ScoredChunk(BaseModel):
    id: str
    text: str
    source: str
    title: str
    position: int
    total_chunks: int
    vector_score: float = 0.0
    rerank_score: float | None = None


class Citation(BaseModel):
    index: int
    chunk_id: str
    title: str
    source: str
    position: int
    snippet: str
    score: float


class TimingBreakdown(BaseModel):
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    mmr_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class UsageEstimate(BaseModel):
    embed_tokens: int = 0
    rerank_queries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class IngestRequest(BaseModel):
    text: str
    source: str = Field(default="pasted-text", max_length=200)
    title: str = Field(default="Untitled Document", max_length=200)


class IngestResponse(BaseModel):
    ok: bool
    source: str
    title: str
    chunks_created: int
    upserted: int
    timing_ms: float
    usage: UsageEstimate


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = Field(default=None, ge=1, le=50)
    rerank_top_n: int | None = Field(default=None, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    no_answer: bool
    citations: list[Citation]
    retrieved_count: int
    mmr_count: int
    reranked_chunks: list[ScoredChunk]
    timing: TimingBreakdown
    usage: UsageEstimate
