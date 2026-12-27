import json

import httpx

from backend.app.config import AppConfig
from backend.app.llm import generate_grounded_answer
from backend.app.models import ScoredChunk


def _cfg() -> AppConfig:
    return AppConfig(
        qdrant_url="https://example.qdrant.io",
        qdrant_api_key="q",
        qdrant_collection="minirag_chunks",
        gemini_api_key="g-test",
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


def test_no_answer_when_empty_or_low_score():
    answer, citations, no_answer, in_tok, out_tok = generate_grounded_answer(_cfg(), "who?", [])
    assert no_answer is True
    assert citations == []
    assert in_tok == 0 and out_tok == 0
    assert "could not find" in answer.lower()

    low = [
        ScoredChunk(
            id="c1", text="unrelated", source="s", title="t", position=0, total_chunks=1, rerank_score=0.05
        )
    ]
    _, citations2, no_answer2, _, _ = generate_grounded_answer(_cfg(), "who?", low)
    assert no_answer2 is True
    assert citations2 == []


def test_grounded_answer_builds_citations_and_prompt():
    chunks = [
        ScoredChunk(
            id="c1",
            text="Qdrant stores 768-dimensional vectors using cosine distance.",
            source="doc.md",
            title="Arch",
            position=0,
            total_chunks=2,
            rerank_score=0.88,
        )
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        prompt_text = body["contents"][0]["parts"][0]["text"]
        assert "[1]" in prompt_text
        assert "768-dimensional" in prompt_text
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Qdrant uses 768-dim cosine vectors [1]."}]}}
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 12},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        answer, citations, no_answer, in_tok, out_tok = generate_grounded_answer(
            _cfg(), "What vectors does Qdrant use?", chunks, client=client
        )

    assert no_answer is False
    assert "[1]" in answer
    assert len(citations) == 1
    assert citations[0].index == 1
    assert citations[0].chunk_id == "c1"
    assert in_tok == 120
    assert out_tok == 12
