from chunkwitness.chunking import Chunk
from chunkwitness.retrievers.base import RetrievedChunk
from chunkwitness.retrievers.bm25 import BM25Retriever
from chunkwitness.retrievers.embedding import EmbeddingRetriever
from chunkwitness.retrievers.hybrid import HybridRetriever


class StubRetriever:
    """Always returns the same fixed ranking, ignoring the query."""

    def __init__(self, ranking: list[str]):
        self._ranking = ranking

    def index(self, chunks):
        pass

    def retrieve(self, query, k):
        return [RetrievedChunk(chunk_id=cid, score=1.0) for cid in self._ranking[:k]]


def make_chunks():
    return [
        Chunk(chunk_id="c0", doc_id="d", text="the cat sat on the mat", word_start=0, word_end=6),
        Chunk(chunk_id="c1", doc_id="d", text="dogs bark at the mailman", word_start=0, word_end=5),
        Chunk(chunk_id="c2", doc_id="d", text="cats and dogs are both popular pets", word_start=0, word_end=7),
    ]


def test_hybrid_rrf_score_matches_formula():
    stub_a = StubRetriever(["c0", "c1", "c2"])
    stub_b = StubRetriever(["c1", "c0", "c2"])
    retriever = HybridRetriever([stub_a, stub_b], rrf_k=60)
    retriever.index(make_chunks())

    ranking = retriever.retrieve("anything", k=3)
    hits = {h.chunk_id: h.score for h in ranking}

    # c0 is rank 1 in stub_a and rank 2 in stub_b; c1 is rank 2 then rank 1.
    expected_c0 = 1.0 / 61 + 1.0 / 62
    expected_c1 = 1.0 / 62 + 1.0 / 61
    assert abs(hits["c0"] - expected_c0) < 1e-12
    assert abs(hits["c1"] - expected_c1) < 1e-12
    # c0 and c1 land on an exactly tied fused score; the tie-break is chunk_id order.
    assert [h.chunk_id for h in ranking][:2] == ["c0", "c1"]


def test_hybrid_surfaces_a_chunk_only_one_retriever_found():
    stub_a = StubRetriever(["c0"])
    stub_b = StubRetriever(["c2"])
    retriever = HybridRetriever([stub_a, stub_b], rrf_k=60)
    retriever.index(make_chunks())

    ranked_ids = [h.chunk_id for h in retriever.retrieve("anything", k=3)]
    assert set(ranked_ids) == {"c0", "c2"}


def test_hybrid_respects_k_cutoff():
    retriever = HybridRetriever([BM25Retriever(), EmbeddingRetriever(dim=64)])
    retriever.index(make_chunks())
    hits = retriever.retrieve("cats dogs", k=1)
    assert len(hits) == 1


def test_hybrid_empty_index_returns_no_hits():
    retriever = HybridRetriever([BM25Retriever(), EmbeddingRetriever(dim=64)])
    retriever.index([])
    assert retriever.retrieve("cat", k=3) == []


def test_hybrid_rejects_empty_retriever_list():
    try:
        HybridRetriever([])
    except ValueError:
        return
    raise AssertionError("expected ValueError for empty retriever list")
