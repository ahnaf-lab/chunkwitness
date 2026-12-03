"""Runs a retriever against a golden set and scores the results.

This is the end-to-end pipeline: indexed chunks + golden queries go in, a
per-query and aggregate scorecard comes out, including which gold chunks were
missed and where they actually ranked.
"""

from dataclasses import dataclass

from .chunking import Chunk
from .golden import GoldenSet
from .metrics import first_hit_rank, mrr, ndcg_at_k, recall_at_k
from .retrievers.base import Retriever


@dataclass(frozen=True)
class MissedChunk:
    chunk_id: str
    grade: int
    actual_rank: int | None  # None means it was never retrieved at all


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    query: str
    ranked_chunk_ids: list[str]
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    missed: list[MissedChunk]
    gold_grades: dict[str, int]


@dataclass(frozen=True)
class EvalReport:
    k: int
    retriever_name: str
    query_results: list[QueryResult]

    @property
    def mean_recall_at_k(self) -> float:
        return _mean(r.recall_at_k for r in self.query_results)

    @property
    def mean_mrr(self) -> float:
        return _mean(r.mrr for r in self.query_results)

    @property
    def mean_ndcg_at_k(self) -> float:
        return _mean(r.ndcg_at_k for r in self.query_results)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def run_eval(
    chunks: list[Chunk],
    golden_set: GoldenSet,
    retriever: Retriever,
    k: int,
    retriever_name: str = "retriever",
) -> EvalReport:
    retriever.index(chunks)
    total_chunks = len(chunks)

    query_results = []
    for gq in golden_set.queries:
        grades = gq.relevance_grades()
        gold_ids = set(grades)

        full_ranking = retriever.retrieve(gq.query, k=total_chunks)
        ranked_ids = [hit.chunk_id for hit in full_ranking]

        missed = [
            MissedChunk(
                chunk_id=chunk_id,
                grade=grade,
                actual_rank=first_hit_rank({chunk_id}, ranked_ids),
            )
            for chunk_id, grade in grades.items()
            if chunk_id not in ranked_ids[:k]
        ]

        query_results.append(
            QueryResult(
                query_id=gq.query_id,
                query=gq.query,
                ranked_chunk_ids=ranked_ids[:k],
                recall_at_k=recall_at_k(gold_ids, ranked_ids, k),
                mrr=mrr(gold_ids, ranked_ids),
                ndcg_at_k=ndcg_at_k(grades, ranked_ids, k),
                missed=missed,
                gold_grades=grades,
            )
        )

    return EvalReport(k=k, retriever_name=retriever_name, query_results=query_results)
