from __future__ import annotations

import math

from backend.app.models import ScoredChunk


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def select_mmr(
    query_vec: list[float],
    candidates: list[tuple[ScoredChunk, list[float]]],
    top_k: int,
    lambda_param: float = 0.7,
) -> list[ScoredChunk]:
    if not candidates or top_k <= 0:
        return []
    if len(candidates) <= top_k:
        return [c for c, _ in candidates]

    selected_idx: list[int] = []
    remaining = list(range(len(candidates)))
    query_sims = [cosine_similarity(query_vec, vec) for _, vec in candidates]

    while remaining and len(selected_idx) < top_k:
        if not selected_idx:
            best = max(remaining, key=lambda i: query_sims[i])
        else:
            def _mmr_score(i: int) -> float:
                max_sim = max(
                    cosine_similarity(candidates[i][1], candidates[j][1])
                    for j in selected_idx
                )
                return lambda_param * query_sims[i] - (1.0 - lambda_param) * max_sim

            best = max(remaining, key=_mmr_score)
        selected_idx.append(best)
        remaining.remove(best)

    return [candidates[i][0] for i in selected_idx]
