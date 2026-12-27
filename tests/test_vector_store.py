import json

import httpx

from backend.app.config import AppConfig
from backend.app.models import ChunkRecord
from backend.app.vector_store import ensure_collection, search_similar, upsert_chunks


def _cfg() -> AppConfig:
    return AppConfig(
        qdrant_url="https://example.qdrant.io:6333",
        qdrant_api_key="test-key",
        qdrant_collection="minirag_chunks",
        gemini_api_key="g",
        gemini_embed_model="gemini-embedding-001",
        gemini_llm_model="gemini-2.5-flash",
        embedding_dim=768,
        cohere_api_key="c",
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


def test_ensure_collection_creates_on_404():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, str(req.url), req.content.decode()))
        if req.method == "GET":
            return httpx.Response(404)
        return httpx.Response(200, json={"result": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ensure_collection(_cfg(), client=client)

    assert len(calls) == 2
    assert calls[1][0] == "PUT"
    body = json.loads(calls[1][2])
    assert body["vectors"] == {"size": 768, "distance": "Cosine"}


def test_upsert_and_search_similar():
    chunk = ChunkRecord(
        id="11111111-1111-5111-8111-111111111111",
        text="MiniRAG uses Qdrant Cloud.",
        source="readme.md",
        title="MiniRAG",
        position=0,
        total_chunks=1,
        char_start=0,
        char_end=26,
        content_hash="abc",
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/points"):
            payload = json.loads(req.content.decode())
            assert payload["points"][0]["id"] == chunk.id
            assert payload["points"][0]["payload"]["source"] == "readme.md"
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if req.url.path.endswith("/points/search"):
            payload = json.loads(req.content.decode())
            assert payload["with_payload"] is True
            assert payload["with_vector"] is True
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": chunk.id,
                            "score": 0.91,
                            "vector": [1.0, 0.0],
                            "payload": chunk.model_dump(),
                        }
                    ]
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert upsert_chunks(_cfg(), [chunk], [[1.0, 0.0]], client=client) == 1
        results = search_similar(_cfg(), [1.0, 0.0], top_k=5, client=client)

    assert len(results) == 1
    assert results[0][0].id == chunk.id
    assert results[0][0].vector_score == 0.91
    assert results[0][1] == [1.0, 0.0]
