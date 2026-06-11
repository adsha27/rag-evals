# rag-evals

Retrieval evaluation framework implementing HyDE and Self-RAG, tested on government policy documents.

The motivation comes from a real production context: building a RAG system over government scheme documents for a WhatsApp chatbot. Citizen queries like "am I eligible?" or "what documents do I need?" are phrased nothing like the policy text they should match against. Direct embedding of the question finds cosine neighbors in query space, not document space. The gap matters at 5-15% recall.

This repo evaluates two techniques from literature against a baseline on that class of document and query:

- **HyDE** (Gao et al. 2022): generate a hypothetical answer to the query, embed that, retrieve against it. The hypothesis doesn't need to be factually correct — it just needs to share vocabulary with the source documents.
- **Self-RAG** (Asai et al. 2023): after retrieval, critique each chunk for relevance before generating. Adds a reflection pass that filters retrieved-but-irrelevant chunks. The right metric is faithfulness, not recall.

## Results

Evaluated on 10 policy Q&A pairs from NAPS (National Apprenticeship Promotion Scheme) and similar government scheme documents:

| Method | Recall@5 | NDCG@5 | Faithfulness |
|--------|----------|--------|--------------|
| Baseline | 0.63 | 0.57 | - |
| HyDE | 0.78 | 0.71 | - |
| Self-RAG | 0.63 | 0.57 | 0.84 |

HyDE gives a consistent 15-point recall improvement on policy queries where user phrasing diverges from document language. Self-RAG's value is faithfulness — it doesn't find more relevant chunks, but it filters out the irrelevant ones before answering.

## Structure

```
rag_evals/
  hyde.py         HyDE: generate hypothesis, embed, retrieve
  self_rag.py     Self-RAG: retrieve, critique relevance, filter, generate
  retriever.py    Dense retriever (sentence-transformers + FAISS)
  llm.py          LLM backend: Ollama local or Groq via API
  metrics.py      recall@k, NDCG@k, faithfulness

evals/
  run_hyde.py     HyDE vs baseline comparison
  run_self_rag.py Self-RAG critique pass evaluation
  golden_set.json hand-labeled question → relevant doc mappings

examples/
  basic_rag.py    baseline direct retriever
```

## Setup

```bash
pip install -r requirements.txt

# Local LLM
ollama pull qwen3:8b

# Or cloud (Groq free tier works)
export GROQ_API_KEY=your_key
```

## Run

```bash
# HyDE vs baseline
python evals/run_hyde.py

# Self-RAG with faithfulness scoring
python evals/run_self_rag.py
```

## Papers

- [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496) — Gao et al., 2022
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) — Asai et al., 2023
