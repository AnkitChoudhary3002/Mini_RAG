import httpx
from fastapi.testclient import TestClient

from backend.app import main as app_main
from backend.app.config import AppConfig
from backend.app.models import ScoredChunk


def _cfg(missing: bool = False) -> AppConfig:
    return AppConfig(
        qdrant_url="" if missing else "https://example.qdrant.io:6333",
        qdrant_api_key="" if missing else "secret-qdrant",
        qdrant_collection="minirag_chunks",
        gemini_api_key="" if missing else "secret-gemini",
        gemini_embed_model="gemini-embedding-001",
        gemini_llm_model="gemini-2.5-flash",
        embedding_dim=768,
        cohere_api_key="" if missing else "secret-cohere",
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


def test_health_does_not_leak_secrets(monkeypatch):
    monkeypatch.setattr(app_main, "get_config", lambda: _cfg())
    client = TestClient(app_main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    text = resp.text
    assert "secret-qdrant" not in text
    assert "secret-gemini" not in text
    assert "secret-cohere" not in text
    assert resp.json()["configured"] is True


def test_ingest_validation_and_missing_env(monkeypatch):
    monkeypatch.setattr(app_main, "get_config", lambda: _cfg())
    client = TestClient(app_main.app)
    assert client.post("/ingest", json={"text": "   "}).status_code == 400
    assert client.post("/ingest", json={"text": "x" * 600_000}).status_code == 413

    monkeypatch.setattr(app_main, "get_config", lambda: _cfg(missing=True))
    r503 = client.post("/ingest", json={"text": "hello world"})
    assert r503.status_code == 503
    assert "missing_env" in r503.json()


def test_query_empty_and_no_results(monkeypatch):
    monkeypatch.setattr(app_main, "get_config", lambda: _cfg())
    monkeypatch.setattr(app_main, "embed_texts", lambda *a, **kw: ([[1.0, 0.0]], 5))
    monkeypatch.setattr(app_main, "search_similar", lambda *a, **kw: [])
    client = TestClient(app_main.app)

    assert client.post("/query", json={"query": ""}).status_code == 400
    resp = client.post("/query", json={"query": "anything?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["no_answer"] is True
    assert body["citations"] == []


def test_query_upstream_429_maps_cleanly_without_secret_leak(monkeypatch):
    monkeypatch.setattr(app_main, "get_config", lambda: _cfg())

    def boom(*a, **kw):
        req = httpx.Request("POST", "https://example.com?key=secret-gemini")
        raise httpx.HTTPStatusError("rate limit", request=req, response=httpx.Response(429, request=req))

    monkeypatch.setattr(app_main, "embed_texts", boom)
    client = TestClient(app_main.app)
    resp = client.post("/query", json={"query": "hello"})
    assert resp.status_code == 429
    assert "secret-gemini" not in resp.text


def test_query_full_pipeline_success(monkeypatch):
    monkeypatch.setattr(app_main, "get_config", lambda: _cfg())
    chunk = ScoredChunk(
        id="c1", text="FastAPI powers MiniRAG.", source="doc.md", title="Doc", position=0, total_chunks=1, vector_score=0.9
    )
    monkeypatch.setattr(app_main, "embed_texts", lambda *a, **kw: ([[1.0, 0.0]], 8))
    monkeypatch.setattr(app_main, "search_similar", lambda *a, **kw: [(chunk, [1.0, 0.0])])
    monkeypatch.setattr(
        app_main, "rerank_chunks", lambda *a, **kw: [chunk.model_copy(update={"rerank_score": 0.87})]
    )
    monkeypatch.setattr(
        app_main,
        "generate_grounded_answer",
        lambda *a, **kw: (
            "FastAPI powers MiniRAG [1].",
            [
                {
                    "index": 1,
                    "chunk_id": "c1",
                    "title": "Doc",
                    "source": "doc.md",
                    "position": 0,
                    "snippet": "FastAPI powers MiniRAG.",
                    "score": 0.87,
                }
            ],
            False,
            100,
            20,
        ),
    )
    client = TestClient(app_main.app)
    resp = client.post("/query", json={"query": "What powers MiniRAG?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["no_answer"] is False
    assert "[1]" in body["answer"]
    assert len(body["citations"]) == 1
    assert body["usage"]["estimated_cost_usd"] > 0
