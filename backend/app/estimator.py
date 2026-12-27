from __future__ import annotations

import math

from backend.app.models import UsageEstimate

# shortcut: rough public list-price estimates per 1M tokens / 1K rerank queries; update when provider pricing changes.
_EMBED_USD_PER_1M = 0.15
_LLM_INPUT_USD_PER_1M = 0.30
_LLM_OUTPUT_USD_PER_1M = 2.50
_RERANK_USD_PER_1K = 2.00


def estimate_tokens(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def estimate_query_cost(
    embed_tokens: int = 0,
    rerank_queries: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> UsageEstimate:
    cost = (
        (embed_tokens / 1_000_000) * _EMBED_USD_PER_1M
        + (rerank_queries / 1_000) * _RERANK_USD_PER_1K
        + (input_tokens / 1_000_000) * _LLM_INPUT_USD_PER_1M
        + (output_tokens / 1_000_000) * _LLM_OUTPUT_USD_PER_1M
    )
    return UsageEstimate(
        embed_tokens=embed_tokens,
        rerank_queries=rerank_queries,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=round(cost, 6),
    )
