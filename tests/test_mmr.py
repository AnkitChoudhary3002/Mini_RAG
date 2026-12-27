import pytest

from backend.app.mmr import cosine_similarity, select_mmr
from backend.app.models import ScoredChunk


def _chunk(cid: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        id=cid, text=cid, source="s", title="t", position=0, total_chunks=1, vector_score=score
    )


def test_cosine_similarity_basic():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_select_mmr_prefers_diversity_over_duplicate():
    query = [1.0, 0.0, 0.0]
    candidates = [
        (_chunk("a", 0.95), [0.8, 0.6, 0.0]),
        (_chunk("a_dup", 0.94), [0.79, 0.61, 0.0]),
        (_chunk("b_diverse", 0.90), [0.75, -0.66, 0.0]),
    ]
    selected = select_mmr(query, candidates, top_k=2, lambda_param=0.7)
    assert [c.id for c in selected] == ["a", "b_diverse"]


def test_select_mmr_empty_and_larger_top_k():
    assert select_mmr([1.0, 0.0], [], top_k=5) == []
    one = [(_chunk("only", 0.5), [1.0, 0.0])]
    assert [c.id for c in select_mmr([1.0, 0.0], one, top_k=5)] == ["only"]
