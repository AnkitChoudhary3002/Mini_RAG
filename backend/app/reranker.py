from __future__ import annotations

import httpx

from backend.app.config import AppConfig
from backend.app.models import ScoredChunk

_TIMEOUT = 30.0
_COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"


def rerank_chunks(
    config: AppConfig,
    query: str,
    chunks: list[ScoredChunk],
    top_n: int,
    client: httpx.Client | None = None,
) -> list[ScoredChunk]:
    if not chunks or top_n <= 0:
        return []

    own = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        resp = http.post(
            _COHERE_RERANK_URL,
            headers={
                "Authorization": f"Bearer {config.cohere_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.cohere_rerank_model,
                "query": query,
                "documents": [c.text for c in chunks],
                "top_n": min(top_n, len(chunks)),
            },
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        ranked: list[ScoredChunk] = []
        for item in results:
            idx = int(item["index"])
            score = float(item["relevance_score"])
            ranked.append(chunks[idx].model_copy(update={"rerank_score": score}))
        ranked.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[:top_n]
    finally:
        if own:
            http.close()
