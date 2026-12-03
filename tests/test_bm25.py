from chunkwitness.chunking import Chunk
from chunkwitness.retrievers.bm25 import BM25Retriever


def make_chunks():
    return [
        Chunk(chunk_id="c0", doc_id="d", text="the cat sat on the mat", word_start=0, word_end=6),
        Chunk(chunk_id="c1", doc_id="d", text="dogs bark at the mailman", word_start=0, word_end=5),
        Chunk(chunk_id="c2", doc_id="d", text="cats and dogs are both popular pets", word_start=0, word_end=7),
    ]


def test_bm25_ranks_exact_term_match_first():
    retriever = BM25Retriever()
    retriever.index(make_chunks())
    hits = retriever.retrieve("cat", k=3)
    assert hits[0].chunk_id == "c0"
    assert hits[0].score > 0


def test_bm25_excludes_chunks_with_no_matching_terms():
    retriever = BM25Retriever()
    retriever.index(make_chunks())
    hits = retriever.retrieve("mailman", k=3)
    assert [h.chunk_id for h in hits] == ["c1"]


def test_bm25_respects_k_cutoff():
    retriever = BM25Retriever()
    retriever.index(make_chunks())
    hits = retriever.retrieve("cats dogs", k=1)
    assert len(hits) == 1


def test_bm25_empty_query_returns_no_hits():
    retriever = BM25Retriever()
    retriever.index(make_chunks())
    assert retriever.retrieve("???", k=3) == []


def test_bm25_empty_index_returns_no_hits():
    retriever = BM25Retriever()
    retriever.index([])
    assert retriever.retrieve("cat", k=3) == []
