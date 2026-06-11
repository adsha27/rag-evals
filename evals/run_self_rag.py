"""
Self-RAG eval: measures retrieval recall + faithfulness of generated answers.

Run: python evals/run_self_rag.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from examples.basic_rag import SAMPLE_DOCS
from rag_evals.retriever import DenseRetriever
from rag_evals import self_rag, metrics

K = 5


def run():
    retriever = DenseRetriever()
    retriever.add(SAMPLE_DOCS)

    with open(os.path.join(os.path.dirname(__file__), "golden_set.json")) as f:
        golden = json.load(f)

    baseline_results = []
    self_rag_results = []
    faithfulness_scores = []

    for item in golden:
        q = item["question"]
        relevant = set(item["relevant_doc_ids"])

        # Baseline
        baseline_chunks = retriever.retrieve(q, k=K)
        baseline_results.append({
            "retrieved_ids": [c.doc_id for c in baseline_chunks],
            "relevant_ids": list(relevant),
        })

        # Self-RAG
        result = self_rag.retrieve_and_generate(q, retriever, k=K)
        self_rag_results.append({
            "retrieved_ids": [c.doc_id for c in result.relevant],
            "relevant_ids": list(relevant),
        })
        faithfulness_scores.append(result.faithfulness)
        print(f"  [{item['id']}] faithfulness={result.faithfulness:.2f} relevant={len(result.relevant)}/{K}")

    b = metrics.evaluate(baseline_results, k=K)
    s = metrics.evaluate(self_rag_results, k=K)
    avg_faith = sum(faithfulness_scores) / len(faithfulness_scores)

    print(f"\nSelf-RAG eval — {len(golden)} questions, k={K}")
    print(f"\n{'Method':<12} {'Recall@5':>10} {'NDCG@5':>10} {'Faithfulness':>14}")
    print("-" * 50)
    print(f"{'Baseline':<12} {b[f'recall@{K}']:>10.3f} {b[f'ndcg@{K}']:>10.3f} {'N/A':>14}")
    print(f"{'Self-RAG':<12} {s[f'recall@{K}']:>10.3f} {s[f'ndcg@{K}']:>10.3f} {avg_faith:>14.3f}")


if __name__ == "__main__":
    run()
