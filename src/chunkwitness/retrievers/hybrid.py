"""Hybrid retriever: fuses rankings from multiple retrievers with
Reciprocal Rank Fusion (RRF).

Reference: Cormack, Clarke & Buettcher, "Reciprocal Rank Fusion Outperforms
Condorcet and Individual Rank Learning Methods" (2009). BM25 scores and
cosine similarities live on different, incomparable scales, so fusing them
by adding the raw numbers together would let whichever retriever happens to
produce larger scores dominate. RRF sidesteps that by only looking at each
chunk's *rank* within each retriever's own list:

    rrf_score(chunk) = sum over retrievers r of  1 / (rrf_k + rank_r(chunk))

A chunk missing from a retriever's ranking simply contributes 0 from that
retriever. `rrf_k` dampens the influence of very high ranks so the fused
order isn't dominated by whichever single retriever ranked something #1.
"""

from ..chunking import Chunk
from .base import RetrievedChunk, Retriever


class HybridRetriever:
    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self._retrievers = retrievers
        self._rrf_k = rrf_k
        self._total_chunks = 0

    def index(self, chunks: list[Chunk]) -> None:
        self._total_chunks = len(chunks)
        for retriever in self._retrievers:
            retriever.index(chunks)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._total_chunks == 0:
            return []

        fused_scores: dict[str, float] = {}
        for retriever in self._retrievers:
            ranking = retriever.retrieve(query, k=self._total_chunks)
            for rank, hit in enumerate(ranking, start=1):
                fused_scores[hit.chunk_id] = (
                    fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (self._rrf_k + rank)
                )

        ranked_ids = sorted(fused_scores, key=lambda cid: (-fused_scores[cid], cid))
        hits = [RetrievedChunk(chunk_id=cid, score=fused_scores[cid]) for cid in ranked_ids]
        return hits[:k]
