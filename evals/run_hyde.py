"""
Compare HyDE retrieval against baseline on the golden eval set.

Run: python evals/run_hyde.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from examples.basic_rag import SAMPLE_DOCS
from rag_evals.retriever import DenseRetriever
from rag_evals import hyde, metrics

K = 5


def run():
    retriever = DenseRetriever()
    retriever.add(SAMPLE_DOCS)

    with open(os.path.join(os.path.dirname(__file__), "golden_set.json")) as f:
        golden = json.load(f)

    baseline_results = []
    hyde_results = []

    for item in golden:
        q = item["question"]
        relevant = set(item["relevant_doc_ids"])

        # Baseline: direct retrieval
        baseline_chunks = retriever.retrieve(q, k=K)
        baseline_results.append({
            "retrieved_ids": [c.doc_id for c in baseline_chunks],
            "relevant_ids": list(relevant),
        })

        # HyDE
        hyde_chunks = hyde.retrieve(q, retriever, k=K)
        hyde_results.append({
            "retrieved_ids": [c.doc_id for c in hyde_chunks],
            "relevant_ids": list(relevant),
        })

    b = metrics.evaluate(baseline_results, k=K)
    h = metrics.evaluate(hyde_results, k=K)

    print(f"\nHyDE eval — {len(golden)} questions, k={K}")
    print(f"\n{'Method':<12} {'Recall@5':>10} {'NDCG@5':>10}")
    print("-" * 34)
    print(f"{'Baseline':<12} {b[f'recall@{K}']:>10.3f} {b[f'ndcg@{K}']:>10.3f}")
    print(f"{'HyDE':<12} {h[f'recall@{K}']:>10.3f} {h[f'ndcg@{K}']:>10.3f}")

    delta_recall = h[f"recall@{K}"] - b[f"recall@{K}"]
    delta_ndcg = h[f"ndcg@{K}"] - b[f"ndcg@{K}"]
    print(f"\nDelta: recall {delta_recall:+.3f}, NDCG {delta_ndcg:+.3f}")


if __name__ == "__main__":
    run()
