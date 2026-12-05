from chunkwitness.chunking import Chunk
from chunkwitness.retrievers.adapter import FunctionEmbeddingRetriever

_VOCAB = ("cat", "dog", "mat", "bark")


def bag_of_words(text: str) -> list[float]:
    words = text.lower().split()
    return [float(words.count(term)) for term in _VOCAB]


def make_chunks():
    return [
        Chunk(chunk_id="c0", doc_id="d", text="the cat sat on the mat", word_start=0, word_end=6),
        Chunk(chunk_id="c1", doc_id="d", text="dogs bark at the mailman", word_start=0, word_end=5),
    ]


def test_adapter_ranks_by_cosine_similarity_of_user_vectors():
    retriever = FunctionEmbeddingRetriever(bag_of_words)
    retriever.index(make_chunks())
    hits = retriever.retrieve("cat mat", k=2)
    assert hits[0].chunk_id == "c0"
    assert hits[0].score > 0


def test_adapter_respects_k_cutoff():
    retriever = FunctionEmbeddingRetriever(bag_of_words)
    retriever.index(make_chunks())
    assert len(retriever.retrieve("cat dog bark mat", k=1)) == 1


def test_adapter_empty_query_vector_returns_no_hits():
    retriever = FunctionEmbeddingRetriever(bag_of_words)
    retriever.index(make_chunks())
    assert retriever.retrieve("nothing matches here", k=2) == []


def test_adapter_empty_index_returns_no_hits():
    retriever = FunctionEmbeddingRetriever(bag_of_words)
    retriever.index([])
    assert retriever.retrieve("cat", k=2) == []
