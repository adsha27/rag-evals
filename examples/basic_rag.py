"""
Baseline RAG: direct query embedding (no HyDE or Self-RAG).
Use this as the comparison baseline when running evals.

Run:
  python examples/basic_rag.py --index   # build index from sample docs
  python examples/basic_rag.py           # interactive Q&A
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_evals.retriever import DenseRetriever, Document
from rag_evals import llm

SAMPLE_DOCS = [
    Document(id="d1", text="The Eiffel Tower is located in Paris, France. It was built in 1889 as the entrance arch for the 1889 World's Fair."),
    Document(id="d2", text="Python is a high-level programming language created by Guido van Rossum and first released in 1991. It emphasizes code readability."),
    Document(id="d3", text="Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce oxygen and energy in the form of glucose."),
    Document(id="d4", text="The mitochondria is often called the powerhouse of the cell because it generates most of the cell's supply of ATP, used as a source of chemical energy."),
    Document(id="d5", text="The speed of light in a vacuum is approximately 299,792,458 metres per second, often denoted as c in physics equations."),
    Document(id="d6", text="Machine learning is a subset of artificial intelligence where systems learn from data to improve their performance on tasks without being explicitly programmed."),
    Document(id="d7", text="The Amazon River in South America is the largest river by discharge of water in the world. It flows through Brazil, Peru, and Colombia."),
    Document(id="d8", text="DNA, or deoxyribonucleic acid, carries the genetic instructions for the development, functioning, and reproduction of all known living organisms."),
]

INDEX_PATH = "/tmp/rag_evals_baseline_index.json"


def build_index(retriever: DenseRetriever):
    retriever.add(SAMPLE_DOCS)
    print(f"Indexed {len(SAMPLE_DOCS)} documents")


def answer(question: str, retriever: DenseRetriever, k: int = 3) -> str:
    chunks = retriever.retrieve(question, k=k)
    context = "\n\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)
    prompt = f"Answer using only the passages below. Be concise.\n\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.complete(prompt, max_tokens=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true")
    args = parser.parse_args()

    retriever = DenseRetriever()

    if args.index or True:  # always build in-memory for demo
        build_index(retriever)

    print("Baseline RAG (type 'quit' to exit)")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        print(f"Answer: {answer(q, retriever)}")
