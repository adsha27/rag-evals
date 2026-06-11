from rag_evals.metrics import recall_at_k, ndcg_at_k


def test_perfect_recall():
    assert recall_at_k(["d1", "d2", "d3"], {"d1", "d2"}, k=5) == 1.0


def test_zero_recall():
    assert recall_at_k(["d4", "d5"], {"d1"}, k=5) == 0.0


def test_partial_recall():
    assert recall_at_k(["d1", "d3", "d5"], {"d1", "d2"}, k=5) == 0.5


def test_ndcg_perfect():
    score = ndcg_at_k(["d1"], {"d1"}, k=5)
    assert score == 1.0


def test_ndcg_miss():
    score = ndcg_at_k(["d2", "d3"], {"d1"}, k=5)
    assert score == 0.0
