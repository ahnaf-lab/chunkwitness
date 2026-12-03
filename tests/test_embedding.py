import math

from chunkwitness.chunking import Chunk
from chunkwitness.retrievers.embedding import EmbeddingRetriever, embed


def make_chunks():
    return [
        Chunk(chunk_id="c0", doc_id="d", text="the cat sat on the mat", word_start=0, word_end=6),
        Chunk(chunk_id="c1", doc_id="d", text="dogs bark at the mailman", word_start=0, word_end=5),
        Chunk(chunk_id="c2", doc_id="d", text="cats and dogs are both popular pets", word_start=0, word_end=7),
    ]


def test_embed_is_deterministic_across_calls():
    assert embed("hello world", 128) == embed("hello world", 128)


def test_embed_is_unit_normalized_for_nonempty_text():
    vector = embed("the cat sat on the mat", 128)
    norm = math.sqrt(sum(v * v for v in vector))
    assert math.isclose(norm, 1.0, abs_tol=1e-9)


def test_embed_of_empty_text_is_zero_vector():
    assert embed("", 128) == [0.0] * 128


def test_embedding_ranks_lexically_similar_chunk_first():
    retriever = EmbeddingRetriever(dim=256)
    retriever.index(make_chunks())
    hits = retriever.retrieve("cat", k=3)
    assert hits[0].chunk_id == "c0"
    assert hits[0].score > 0


def test_embedding_respects_k_cutoff():
    retriever = EmbeddingRetriever(dim=256)
    retriever.index(make_chunks())
    hits = retriever.retrieve("cats dogs", k=1)
    assert len(hits) == 1


def test_embedding_empty_query_returns_no_hits():
    retriever = EmbeddingRetriever(dim=256)
    retriever.index(make_chunks())
    assert retriever.retrieve("", k=3) == []


def test_embedding_empty_index_returns_no_hits():
    retriever = EmbeddingRetriever(dim=256)
    retriever.index([])
    assert retriever.retrieve("cat", k=3) == []


def test_embedding_rejects_non_positive_dim():
    try:
        EmbeddingRetriever(dim=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for dim=0")
