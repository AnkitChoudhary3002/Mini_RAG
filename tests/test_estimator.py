from backend.app.estimator import estimate_query_cost, estimate_tokens


def test_estimate_tokens_empty_and_normal():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    assert estimate_tokens("a" * 400) == 100


def test_estimate_query_cost_positive_and_itemized():
    est = estimate_query_cost(
        embed_tokens=500,
        rerank_queries=1,
        input_tokens=1200,
        output_tokens=300,
    )
    assert est.embed_tokens == 500
    assert est.input_tokens == 1200
    assert est.output_tokens == 300
    assert est.rerank_queries == 1
    assert est.estimated_cost_usd > 0
