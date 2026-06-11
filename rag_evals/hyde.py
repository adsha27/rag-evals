"""
HyDE: Hypothetical Document Embeddings (Gao et al., 2022)
https://arxiv.org/abs/2212.10496

Instead of embedding the raw question and searching document space,
generate a hypothetical answer to the question, embed that, and use it
to retrieve. The hypothesis doesn't need to be factually correct — it
just needs to share vocabulary and structure with relevant documents.
"""

from rag_evals import llm
from rag_evals.retriever import DenseRetriever, RetrievedChunk


_HYDE_PROMPT = """\
Write a short passage (2-4 sentences) that would directly answer the following question.
Do not preface or explain. Just write the passage as if it is from a document.

Question: {question}

Passage:"""


def generate_hypothesis(question: str) -> str:
    return llm.complete(_HYDE_PROMPT.format(question=question), max_tokens=200)


def retrieve(
    question: str,
    retriever: DenseRetriever,
    k: int = 5,
    n_hypotheses: int = 1,
) -> list[RetrievedChunk]:
    """
    Generate n_hypotheses hypothetical answers, encode each, retrieve, then
    deduplicate and re-rank by max score across hypotheses.
    """
    seen: dict[str, RetrievedChunk] = {}
    for _ in range(n_hypotheses):
        hypothesis = generate_hypothesis(question)
        emb = retriever.encode(hypothesis)
        chunks = retriever.retrieve_by_embedding(emb, k=k)
        for chunk in chunks:
            if chunk.doc_id not in seen or chunk.score > seen[chunk.doc_id].score:
                seen[chunk.doc_id] = chunk

    return sorted(seen.values(), key=lambda c: c.score, reverse=True)[:k]
