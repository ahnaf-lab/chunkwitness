"""A from-scratch Okapi BM25 lexical retriever (no external IR library).

Reference: Robertson & Zaragoza, "The Probabilistic Relevance Framework:
BM25 and Beyond". Scores each chunk against a query as:

    score(D, Q) = sum_t in Q  idf(t) * f(t, D) * (k1 + 1)
                              -----------------------------------------
                              f(t, D) + k1 * (1 - b + b * |D| / avgdl)
"""

import math
from collections import Counter

from ..chunking import Chunk
from ..tokenize import tokenize
from .base import RetrievedChunk


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._chunk_ids: list[str] = []
        self._doc_term_counts: list[Counter] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter = Counter()
        self._avg_doc_length = 0.0
        self._n_docs = 0

    def index(self, chunks: list[Chunk]) -> None:
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._doc_term_counts = []
        self._doc_lengths = []
        self._doc_freq = Counter()
        for chunk in chunks:
            counts = Counter(tokenize(chunk.text))
            self._doc_term_counts.append(counts)
            self._doc_lengths.append(sum(counts.values()))
            for term in counts:
                self._doc_freq[term] += 1
        self._n_docs = len(chunks)
        self._avg_doc_length = (sum(self._doc_lengths) / self._n_docs) if self._n_docs else 0.0

    def _idf(self, term: str) -> float:
        n = self._doc_freq.get(term, 0)
        return math.log((self._n_docs - n + 0.5) / (n + 0.5) + 1)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._n_docs == 0:
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores = [0.0] * self._n_docs
        for term in set(query_terms):
            idf = self._idf(term)
            if idf <= 0:
                continue
            for i in range(self._n_docs):
                freq = self._doc_term_counts[i].get(term, 0)
                if freq == 0:
                    continue
                dl = self._doc_lengths[i]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self._avg_doc_length)
                scores[i] += idf * (freq * (self.k1 + 1)) / denom

        ranked = sorted(range(self._n_docs), key=lambda i: (-scores[i], self._chunk_ids[i]))
        hits = [
            RetrievedChunk(chunk_id=self._chunk_ids[i], score=scores[i])
            for i in ranked
            if scores[i] > 0
        ]
        return hits[:k]
