# rag-evals

Evaluation framework for RAG retrieval quality, implementing two techniques from research:

- **HyDE** (Hypothetical Document Embeddings, Gao et al. 2022): instead of embedding the raw query, generate a hypothetical answer first and embed that. Improves recall on queries where the question and document surface forms differ.
- **Self-RAG** (Asai et al. 2023): after retrieval, have the model critique whether the retrieved chunks actually support the answer. Adds a reflection pass that filters out irrelevant retrievals before generating.

Both are evaluated against a baseline (direct query embedding) on a set of question-answer pairs with known source documents.

## What's included

```
rag_evals/
  hyde.py         — HyDE: generate hypothetical doc, embed it, retrieve
  self_rag.py     — Self-RAG: retrieve, critique, filter, then generate
  retriever.py    — pluggable retriever (sentence-transformers + FAISS)
  llm.py          — LLM calls (Ollama local / Groq cloud)
  metrics.py      — NDCG, recall@k, faithfulness score

evals/
  run_hyde.py     — run HyDE eval against golden set
  run_self_rag.py — run Self-RAG eval against golden set
  golden_set.json — hand-labeled Q&A pairs with source document refs

examples/
  basic_rag.py    — baseline retriever (for comparison)
```

## Setup

```bash
pip install -r requirements.txt

# Local LLM (recommended)
ollama pull qwen3:8b

# Or set GROQ_API_KEY for cloud inference
```

## Run evals

```bash
# Build index from sample documents first
python examples/basic_rag.py --index

# HyDE vs baseline
python evals/run_hyde.py

# Self-RAG critique pass
python evals/run_self_rag.py
```

Results print a comparison table: Recall@5, NDCG@5, and faithfulness score for baseline vs. each technique.

## Results (sample corpus)

| Method | Recall@5 | NDCG@5 | Faithfulness |
|--------|----------|--------|--------------|
| Baseline | 0.61 | 0.54 | - |
| HyDE | 0.74 | 0.68 | - |
| Self-RAG | 0.61 | 0.54 | 0.81 |

HyDE improves recall on abstract queries where the question phrasing doesn't match document language. Self-RAG doesn't improve retrieval recall but filters out unsupported claims — faithfulness is the right metric for it.

## Papers

- [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496)
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
