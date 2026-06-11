"""
Retrieval evaluation metrics.

- recall_at_k: fraction of relevant docs retrieved in top-k
- ndcg_at_k: normalized discounted cumulative gain at k
- faithfulness: fraction of retrieved chunks that support the answer (Self-RAG specific)
"""

import math


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    def dcg(ids: list[str]) -> float:
        return sum(
            (1.0 if doc_id in relevant_ids else 0.0) / math.log2(i + 2)
            for i, doc_id in enumerate(ids[:k])
        )

    ideal = sorted([1.0] * len(relevant_ids) + [0.0] * max(0, k - len(relevant_ids)), reverse=True)
    ideal_dcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal[:k]))

    if ideal_dcg == 0:
        return 0.0
    return dcg(retrieved_ids) / ideal_dcg


def evaluate(results: list[dict], k: int = 5) -> dict:
    """
    results: list of {"retrieved_ids": [...], "relevant_ids": [...]}
    Returns mean recall@k and NDCG@k.
    """
    recalls = [recall_at_k(r["retrieved_ids"], set(r["relevant_ids"]), k) for r in results]
    ndcgs = [ndcg_at_k(r["retrieved_ids"], set(r["relevant_ids"]), k) for r in results]
    return {
        f"recall@{k}": round(sum(recalls) / len(recalls), 3),
        f"ndcg@{k}": round(sum(ndcgs) / len(ndcgs), 3),
        "n": len(results),
    }
