from __future__ import annotations

import httpx

from backend.app.config import AppConfig
from backend.app.estimator import estimate_tokens

_TIMEOUT = 30.0
_BATCH_SIZE = 32


def embed_texts(
    config: AppConfig,
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    client: httpx.Client | None = None,
) -> tuple[list[list[float]], int]:
    if not texts:
        return [], 0

    model = config.gemini_embed_model
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:batchEmbedContents"
    )
    headers = {"x-goog-api-key": config.gemini_api_key, "Content-Type": "application/json"}
    vectors: list[list[float]] = []
    total_tokens = sum(estimate_tokens(t) for t in texts)

    own = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            requests_payload = [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": config.embedding_dim,
                }
                for text in batch
            ]
            resp = http.post(url, headers=headers, json={"requests": requests_payload})
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("embeddings", []):
                vectors.append([float(x) for x in item["values"]])
        return vectors, total_tokens
    finally:
        if own:
            http.close()
