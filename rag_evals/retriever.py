"""
Simple dense retriever backed by FAISS.
Embeds documents with sentence-transformers and stores them in a flat L2 index.
"""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


class DenseRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._encoder = SentenceTransformer(model_name)
        self._index: faiss.IndexFlatIP | None = None
        self._docs: list[Document] = []
        self._dim = self._encoder.get_sentence_embedding_dimension()

    def add(self, docs: list[Document]):
        texts = [d.text for d in docs]
        embeddings = self._encoder.encode(texts, normalize_embeddings=True).astype("float32")
        if self._index is None:
            self._index = faiss.IndexFlatIP(self._dim)
        self._index.add(embeddings)
        self._docs.extend(docs)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        return self._retrieve_embedding(self._encode(query), k)

    def retrieve_by_embedding(self, embedding: np.ndarray, k: int = 5) -> list[RetrievedChunk]:
        return self._retrieve_embedding(embedding.astype("float32"), k)

    def _encode(self, text: str) -> np.ndarray:
        return self._encoder.encode([text], normalize_embeddings=True)[0].astype("float32")

    def _retrieve_embedding(self, emb: np.ndarray, k: int) -> list[RetrievedChunk]:
        if self._index is None or self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(emb.reshape(1, -1), k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = self._docs[idx]
            results.append(RetrievedChunk(
                doc_id=doc.id, text=doc.text,
                score=float(score), metadata=doc.metadata
            ))
        return results

    def encode(self, text: str) -> np.ndarray:
        return self._encode(text)
