from chunkwitness.chunking import Chunk
from chunkwitness.retrievers.plugin import PluginError, load_embedding_fn, load_retriever

RETRIEVER_FILE = "fixtures/plugins/custom_retriever.py"
EMBEDDING_FILE = "fixtures/plugins/custom_embedding.py"


def make_chunks():
    return [
        Chunk(chunk_id="b", doc_id="d", text="irrelevant", word_start=0, word_end=1),
        Chunk(chunk_id="a", doc_id="d", text="irrelevant", word_start=0, word_end=1),
    ]


def test_load_retriever_from_class_spec():
    retriever = load_retriever(f"{RETRIEVER_FILE}:ReverseAlphabeticalRetriever")
    retriever.index(make_chunks())
    hits = retriever.retrieve("anything", k=2)
    assert [h.chunk_id for h in hits] == ["b", "a"]


def test_load_retriever_from_factory_spec():
    retriever = load_retriever(f"{RETRIEVER_FILE}:build_retriever")
    retriever.index(make_chunks())
    hits = retriever.retrieve("anything", k=1)
    assert [h.chunk_id for h in hits] == ["b"]


def test_load_retriever_from_instance_spec():
    retriever = load_retriever(f"{RETRIEVER_FILE}:retriever_instance")
    retriever.index(make_chunks())
    assert len(retriever.retrieve("anything", k=2)) == 2


def test_load_retriever_rejects_malformed_spec():
    try:
        load_retriever("not-a-valid-spec")
    except PluginError:
        return
    raise AssertionError("expected PluginError for a spec with no ':attr' suffix")


def test_load_retriever_rejects_missing_file():
    try:
        load_retriever("fixtures/plugins/does_not_exist.py:Whatever")
    except PluginError:
        return
    raise AssertionError("expected PluginError for a missing plugin file")


def test_load_retriever_rejects_missing_attribute():
    try:
        load_retriever(f"{RETRIEVER_FILE}:NoSuchAttr")
    except PluginError:
        return
    raise AssertionError("expected PluginError for an attribute that doesn't exist")


def test_load_retriever_rejects_non_retriever_attribute():
    try:
        load_retriever(f"{EMBEDDING_FILE}:_VOCAB")
    except PluginError:
        return
    raise AssertionError("expected PluginError for a non-callable, non-retriever attribute")


def test_load_embedding_fn_returns_callable_vector_function():
    embed_fn = load_embedding_fn(f"{EMBEDDING_FILE}:embed")
    vector = embed_fn("the cat sat on the mat")
    assert vector[0] == 1.0  # "cat"
    assert vector[2] == 1.0  # "mat"
    assert vector[3] == 0.0  # "bark"


def test_load_embedding_fn_rejects_non_callable():
    try:
        load_embedding_fn(f"{EMBEDDING_FILE}:_VOCAB")
    except PluginError:
        return
    raise AssertionError("expected PluginError for a non-callable embedding attribute")
