import json

import httpx

from backend.app.config import AppConfig
from backend.app.models import ScoredChunk
from backend.app.reranker import rerank_chunks


def _cfg() -> AppConfig:
    return AppConfig(
        qdrant_url="https://example.qdrant.io",
        qdrant_api_key="q",
        qdrant_collection="minirag_chunks",
        gemini_api_key="g",
        gemini_embed_model="gemini-embedding-001",
        gemini_llm_model="gemini-2.5-flash",
        embedding_dim=768,
        cohere_api_key="c-test",
        cohere_rerank_model="rerank-v3.5",
        chunk_size_tokens=900,
        chunk_overlap_ratio=0.12,
        retrieval_top_k=12,
        mmr_top_k=8,
        mmr_lambda=0.7,
        rerank_top_n=4,
        min_rerank_score=0.15,
        max_ingest_bytes=512000,
        cors_origins=["*"],
    )


def _chunks() -> list[ScoredChunk]:
    return [
        ScoredChunk(id="c0", text="alpha", source="s", title="t", position=0, total_chunks=3, vector_score=0.8),
        ScoredChunk(id="c1", text="beta", source="s", title="t", position=1, total_chunks=3, vector_score=0.7),
        ScoredChunk(id="c2", text="gamma", source="s", title="t", position=2, total_chunks=3, vector_score=0.6),
    ]


def test_rerank_chunks_reorders_and_truncates():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        assert body["model"] == "rerank-v3.5"
        assert body["top_n"] == 2
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.92},
                    {"index": 0, "relevance_score": 0.55},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ranked = rerank_chunks(_cfg(), "find gamma", _chunks(), top_n=2, client=client)

    assert [c.id for c in ranked] == ["c2", "c0"]
    assert ranked[0].rerank_score == 0.92
    assert ranked[1].rerank_score == 0.55


def test_rerank_chunks_empty_returns_empty():
    assert rerank_chunks(_cfg(), "q", [], top_n=4) == []
