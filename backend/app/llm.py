from __future__ import annotations

import httpx

from backend.app.config import AppConfig
from backend.app.estimator import estimate_tokens
from backend.app.models import Citation, ScoredChunk

_TIMEOUT = 45.0
_NO_ANSWER_MSG = (
    "I could not find enough relevant information in the indexed documents to answer this question."
)


def _snippet(text: str, limit: int = 280) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _score_of(chunk: ScoredChunk) -> float:
    return chunk.rerank_score if chunk.rerank_score is not None else chunk.vector_score


def generate_grounded_answer(
    config: AppConfig,
    query: str,
    chunks: list[ScoredChunk],
    client: httpx.Client | None = None,
) -> tuple[str, list[Citation], bool, int, int]:
    if not chunks or _score_of(chunks[0]) < config.min_rerank_score:
        return _NO_ANSWER_MSG, [], True, 0, 0

    context_blocks = []
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[{idx}] Title: {chunk.title} | Source: {chunk.source} (chunk {chunk.position + 1}/{chunk.total_chunks})\n"
            f"{chunk.text}"
        )
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.id,
                title=chunk.title,
                source=chunk.source,
                position=chunk.position,
                snippet=_snippet(chunk.text),
                score=round(_score_of(chunk), 4),
            )
        )

    prompt = (
        "You are a grounded RAG assistant. Answer ONLY using the provided sources below.\n"
        "Cite sources inline using bracketed numbers like [1] or [2].\n"
        "If the sources do not contain the answer, say clearly that you could not find enough information.\n\n"
        f"Question: {query}\n\n"
        "Sources:\n"
        + "\n\n".join(context_blocks)
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.gemini_llm_model}:generateContent"
    )
    headers = {"x-goog-api-key": config.gemini_api_key, "Content-Type": "application/json"}

    own = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        resp = http.post(
            url,
            headers=headers,
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 600},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        answer = "".join(p.get("text", "") for p in parts).strip() or _NO_ANSWER_MSG
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or estimate_tokens(prompt))
        out_tok = int(usage.get("candidatesTokenCount") or estimate_tokens(answer))
        no_answer = "could not find enough information" in answer.lower() and "[" not in answer
        return answer, ([] if no_answer else citations), no_answer, in_tok, out_tok
    finally:
        if own:
            http.close()
