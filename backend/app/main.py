from __future__ import annotations

import logging
import time
import uuid

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.chunker import chunk_text
from backend.app.config import AppConfig, get_config, get_missing_env
from backend.app.embeddings import embed_texts
from backend.app.estimator import estimate_query_cost
from backend.app.llm import generate_grounded_answer
from backend.app.mmr import select_mmr
from backend.app.models import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    TimingBreakdown,
)
from backend.app.reranker import rerank_chunks
from backend.app.vector_store import ensure_collection, search_similar, upsert_chunks

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("minirag")

app = FastAPI(title="MiniRAG API", version="1.0.0")

# Configure permissive CORS by default; tighten via CORS_ORIGINS env in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_config().cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _error_response(status_code: int, error: str, code: str, extra: dict | None = None) -> JSONResponse:
    body = {"error": error, "code": code}
    if extra:
        body.update(extra)
    return JSONResponse(status_code=status_code, content=body)


def _require_configured(config: AppConfig) -> JSONResponse | None:
    missing = get_missing_env(config)
    if missing:
        return _error_response(
            503,
            f"Missing required environment variables: {', '.join(missing)}",
            "missing_env",
            {"missing_env": missing},
        )
    return None


def _map_upstream_error(exc: Exception, req_id: str) -> JSONResponse:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        logger.warning("req_id=%s upstream_status=%s", req_id, status)
        if status == 429:
            return _error_response(429, "Upstream provider rate limit reached. Try again shortly.", "rate_limited")
        return _error_response(502, f"Upstream provider error (HTTP {status}).", "upstream_error")
    if isinstance(exc, httpx.TimeoutException):
        logger.warning("req_id=%s upstream_timeout", req_id)
        return _error_response(504, "Upstream provider request timed out.", "upstream_timeout")
    logger.exception("req_id=%s unexpected_error=%s", req_id, type(exc).__name__)
    return _error_response(500, "Internal server error while processing request.", "internal_error")


@app.get("/health")
def health() -> dict:
    config = get_config()
    missing = get_missing_env(config)
    return {
        "ok": True,
        "configured": len(missing) == 0,
        "missing_env": missing,
        "config": {
            "collection": config.qdrant_collection,
            "embedding_dim": config.embedding_dim,
            "embedding_model": config.gemini_embed_model,
            "rerank_model": config.cohere_rerank_model,
            "llm_model": config.gemini_llm_model,
            "chunk_size_tokens": config.chunk_size_tokens,
            "chunk_overlap_ratio": config.chunk_overlap_ratio,
            "retrieval_top_k": config.retrieval_top_k,
            "mmr_top_k": config.mmr_top_k,
            "mmr_lambda": config.mmr_lambda,
            "rerank_top_n": config.rerank_top_n,
            "min_rerank_score": config.min_rerank_score,
        },
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest):
    req_id = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    config = get_config()

    text = payload.text.strip()
    if not text:
        return _error_response(400, "Text cannot be empty.", "empty_text")
    if len(text.encode("utf-8")) > config.max_ingest_bytes:
        return _error_response(
            413,
            f"Text exceeds maximum size of {config.max_ingest_bytes} bytes.",
            "payload_too_large",
        )

    if (err := _require_configured(config)) is not None:
        return err

    source = payload.source.strip() or "pasted-text"
    title = payload.title.strip() or "Untitled Document"

    try:
        chunks = chunk_text(
            text,
            source=source,
            title=title,
            chunk_size_tokens=config.chunk_size_tokens,
            overlap_ratio=config.chunk_overlap_ratio,
        )
        if not chunks:
            return _error_response(400, "No chunks could be produced from the input text.", "empty_chunks")
        vectors, embed_tokens = embed_texts(
            config, [c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT"
        )
        ensure_collection(config)
        upserted = upsert_chunks(config, chunks, vectors)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info("req_id=%s route=/ingest chunks=%d upserted=%d ms=%.1f", req_id, len(chunks), upserted, elapsed_ms)
        return IngestResponse(
            ok=True,
            source=source,
            title=title,
            chunks_created=len(chunks),
            upserted=upserted,
            timing_ms=elapsed_ms,
            usage=estimate_query_cost(embed_tokens=embed_tokens),
        )
    except Exception as exc:
        return _map_upstream_error(exc, req_id)


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest):
    req_id = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    config = get_config()

    question = payload.query.strip()
    if not question:
        return _error_response(400, "Query cannot be empty.", "empty_query")

    if (err := _require_configured(config)) is not None:
        return err

    top_k = payload.top_k or config.retrieval_top_k
    rerank_top_n = payload.rerank_top_n or config.rerank_top_n
    mmr_top_k = min(config.mmr_top_k, top_k)

    try:
        t_emb = time.perf_counter()
        query_vecs, embed_tokens = embed_texts(config, [question], task_type="RETRIEVAL_QUERY")
        embed_ms = (time.perf_counter() - t_emb) * 1000

        t_ret = time.perf_counter()
        candidates = search_similar(config, query_vecs[0], top_k=top_k)
        retrieve_ms = (time.perf_counter() - t_ret) * 1000

        if not candidates:
            total_ms = (time.perf_counter() - t0) * 1000
            return QueryResponse(
                answer="I could not find enough relevant information in the indexed documents to answer this question.",
                no_answer=True,
                citations=[],
                retrieved_count=0,
                mmr_count=0,
                reranked_chunks=[],
                timing=TimingBreakdown(
                    embed_ms=round(embed_ms, 1),
                    retrieve_ms=round(retrieve_ms, 1),
                    total_ms=round(total_ms, 1),
                ),
                usage=estimate_query_cost(embed_tokens=embed_tokens),
            )

        t_mmr = time.perf_counter()
        mmr_chunks = select_mmr(query_vecs[0], candidates, top_k=mmr_top_k, lambda_param=config.mmr_lambda)
        mmr_ms = (time.perf_counter() - t_mmr) * 1000

        t_rr = time.perf_counter()
        reranked = rerank_chunks(config, question, mmr_chunks, top_n=rerank_top_n)
        rerank_ms = (time.perf_counter() - t_rr) * 1000

        t_llm = time.perf_counter()
        answer, citations, no_answer, in_tok, out_tok = generate_grounded_answer(config, question, reranked)
        llm_ms = (time.perf_counter() - t_llm) * 1000
        total_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "req_id=%s route=/query retrieved=%d mmr=%d reranked=%d no_answer=%s ms=%.1f",
            req_id, len(candidates), len(mmr_chunks), len(reranked), no_answer, total_ms,
        )
        return QueryResponse(
            answer=answer,
            no_answer=no_answer,
            citations=citations,
            retrieved_count=len(candidates),
            mmr_count=len(mmr_chunks),
            reranked_chunks=reranked,
            timing=TimingBreakdown(
                embed_ms=round(embed_ms, 1),
                retrieve_ms=round(retrieve_ms, 1),
                mmr_ms=round(mmr_ms, 1),
                rerank_ms=round(rerank_ms, 1),
                llm_ms=round(llm_ms, 1),
                total_ms=round(total_ms, 1),
            ),
            usage=estimate_query_cost(
                embed_tokens=embed_tokens,
                rerank_queries=1,
                input_tokens=in_tok,
                output_tokens=out_tok,
            ),
        )
    except Exception as exc:
        return _map_upstream_error(exc, req_id)
