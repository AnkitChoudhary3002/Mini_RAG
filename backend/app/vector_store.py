from __future__ import annotations

import httpx

from backend.app.config import AppConfig
from backend.app.models import ChunkRecord, ScoredChunk

_TIMEOUT = 30.0


def _headers(config: AppConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if config.qdrant_api_key:
        headers["api-key"] = config.qdrant_api_key
    return headers


def ensure_collection(config: AppConfig, client: httpx.Client | None = None) -> None:
    url = f"{config.qdrant_url}/collections/{config.qdrant_collection}"
    own = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        resp = http.get(url, headers=_headers(config))
        if resp.status_code == 200:
            return
        if resp.status_code != 404:
            resp.raise_for_status()
        create = http.put(
            url,
            headers=_headers(config),
            json={"vectors": {"size": config.embedding_dim, "distance": "Cosine"}},
        )
        create.raise_for_status()
    finally:
        if own:
            http.close()


def upsert_chunks(
    config: AppConfig,
    chunks: list[ChunkRecord],
    vectors: list[list[float]],
    client: httpx.Client | None = None,
) -> int:
    if not chunks:
        return 0
    url = f"{config.qdrant_url}/collections/{config.qdrant_collection}/points?wait=true"
    points = [
        {"id": chunk.id, "vector": vec, "payload": chunk.model_dump()}
        for chunk, vec in zip(chunks, vectors)
    ]
    own = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        resp = http.put(url, headers=_headers(config), json={"points": points})
        resp.raise_for_status()
        return len(points)
    finally:
        if own:
            http.close()


def search_similar(
    config: AppConfig,
    query_vector: list[float],
    top_k: int,
    client: httpx.Client | None = None,
) -> list[tuple[ScoredChunk, list[float]]]:
    url = f"{config.qdrant_url}/collections/{config.qdrant_collection}/points/search"
    own = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        resp = http.post(
            url,
            headers=_headers(config),
            json={
                "vector": query_vector,
                "limit": top_k,
                "with_payload": True,
                "with_vector": True,
            },
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        items = resp.json().get("result", [])
        results: list[tuple[ScoredChunk, list[float]]] = []
        for item in items:
            payload = item.get("payload") or {}
            vec = item.get("vector") or []
            chunk = ScoredChunk(
                id=str(item["id"]),
                text=str(payload.get("text", "")),
                source=str(payload.get("source", "unknown")),
                title=str(payload.get("title", "Untitled")),
                position=int(payload.get("position", 0)),
                total_chunks=int(payload.get("total_chunks", 1)),
                vector_score=float(item.get("score", 0.0)),
            )
            results.append((chunk, vec))
        return results
    finally:
        if own:
            http.close()
