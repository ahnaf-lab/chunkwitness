"""A from-scratch hashing-based embedding cosine retriever.

Every chunk and query is turned into a fixed-size dense vector using the
hashing trick (Weinberger et al., "Feature Hashing for Large Scale
Multitask Learning"): each token is hashed straight into one of `dim`
buckets, with a hashed sign bit so that unrelated tokens landing in the
same bucket cancel out on average instead of only ever adding up. There is
no training step and no external model; the "embedding" is purely a
deterministic function of the token stream. Chunks and queries that share
vocabulary end up with vectors pointing in a similar direction, which
cosine similarity then ranks.
"""

import hashlib
import math
from collections import Counter

from ..chunking import Chunk
from ..tokenize import tokenize
from .base import RetrievedChunk


def _hash_token(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.sha1(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % dim
    sign = 1.0 if digest[8] & 1 == 0 else -1.0
    return index, sign


def embed(text: str, dim: int) -> list[float]:
    """Hash `text` into a dim-dimensional, L2-normalized vector."""
    vector = [0.0] * dim
    for token, count in Counter(tokenize(text)).items():
        index, sign = _hash_token(token, dim)
        vector[index] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0:
        vector = [v / norm for v in vector]
    return vector


class EmbeddingRetriever:
    def __init__(self, dim: int = 256):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._chunk_ids: list[str] = []
        self._vectors: list[list[float]] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._vectors = [embed(c.text, self.dim) for c in chunks]

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._chunk_ids:
            return []
        query_vector = embed(query, self.dim)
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
