"""Adapter that turns any user-supplied embedding function into a Retriever.

Wraps a plain `embed(text: str) -> vector` callable so it can be indexed and
queried the same way as the built-in retrievers, ranking by cosine similarity
over whatever vectors the function returns. This is the hook for plugging in
a real embedding model (or any other vectorizer) without also having to
implement ranking and retrieval bookkeeping.
"""

import math
from typing import Callable, Sequence

from ..chunking import Chunk
from .base import RetrievedChunk


class FunctionEmbeddingRetriever:
    def __init__(self, embed_fn: Callable[[str], Sequence[float]]):
        self._embed_fn = embed_fn
        self._chunk_ids: list[str] = []
        self._vectors: list[list[float]] = []

    def _embed_normalized(self, text: str) -> list[float]:
        vector = [float(x) for x in self._embed_fn(text)]
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm > 0 else vector

    def index(self, chunks: list[Chunk]) -> None:
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._vectors = [self._embed_normalized(c.text) for c in chunks]

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._chunk_ids:
            return []
        query_vector = self._embed_normalized(query)
        if not any(query_vector):
            return []

        scores = [
            sum(q * d for q, d in zip(query_vector, doc_vector))
            for doc_vector in self._vectors
        ]
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], self._chunk_ids[i]))
        hits = [
            RetrievedChunk(chunk_id=self._chunk_ids[i], score=scores[i])
            for i in ranked
            if scores[i] > 0
        ]
        return hits[:k]
