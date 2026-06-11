"""
Self-RAG: Retrieve, Generate, Critique (Asai et al., 2023)
https://arxiv.org/abs/2310.11511

After retrieval, each chunk is passed through a critique step:
- ISREL: is this chunk relevant to the question?
- ISSUP: does the generated answer use this chunk?

This implementation runs the retrieve-critique loop:
1. Retrieve top-k chunks
2. For each chunk, ask the LLM to rate relevance (yes/no)
3. Filter to relevant-only chunks
4. Generate answer from filtered context
5. For each chunk used, rate whether the answer is supported by it
"""

from dataclasses import dataclass

from rag_evals import llm
from rag_evals.retriever import DenseRetriever, RetrievedChunk


_ISREL_PROMPT = """\
Is the following passage relevant to answering this question?
Reply with only "yes" or "no".

Question: {question}
Passage: {passage}

Relevant:"""

_ISSUP_PROMPT = """\
Does the following answer rely on information from this passage?
Reply with only "yes" or "no".

Passage: {passage}
Answer: {answer}

Supported:"""

_ANSWER_PROMPT = """\
Answer the question using only the passages below. Be concise.

{context}

Question: {question}
Answer:"""


@dataclass
class SelfRAGResult:
    answer: str
    retrieved: list[RetrievedChunk]
    relevant: list[RetrievedChunk]
    faithfulness: float  # fraction of relevant chunks that support the answer


def critique_relevance(question: str, chunk: RetrievedChunk) -> bool:
    resp = llm.complete(_ISREL_PROMPT.format(question=question, passage=chunk.text[:600]), max_tokens=5)
    return resp.strip().lower().startswith("yes")


def critique_support(answer: str, chunk: RetrievedChunk) -> bool:
    resp = llm.complete(_ISSUP_PROMPT.format(passage=chunk.text[:600], answer=answer), max_tokens=5)
    return resp.strip().lower().startswith("yes")


def retrieve_and_generate(
    question: str,
    retriever: DenseRetriever,
    k: int = 5,
) -> SelfRAGResult:
    retrieved = retriever.retrieve(question, k=k)

    relevant = [c for c in retrieved if critique_relevance(question, c)]
    if not relevant:
        relevant = retrieved[:2]  # fallback if all filtered out

    context = "\n\n".join(f"[{i+1}] {c.text}" for i, c in enumerate(relevant))
    answer = llm.complete(_ANSWER_PROMPT.format(context=context, question=question), max_tokens=300)

    support_scores = [critique_support(answer, c) for c in relevant]
    faithfulness = sum(support_scores) / len(support_scores) if support_scores else 0.0

    return SelfRAGResult(
        answer=answer,
        retrieved=retrieved,
        relevant=relevant,
        faithfulness=faithfulness,
    )
