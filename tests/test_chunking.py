import pytest

from chunkwitness.chunking import Document, chunk_document, chunk_documents


def test_chunk_document_no_overlap_covers_all_words():
    doc = Document(doc_id="d1", text=" ".join(f"w{i}" for i in range(10)))
    chunks = chunk_document(doc, chunk_size=4, overlap=0)
    assert [c.chunk_id for c in chunks] == ["d1#0", "d1#1", "d1#2"]
    assert chunks[0].text == "w0 w1 w2 w3"
    assert chunks[-1].text == "w8 w9"


def test_chunk_document_with_overlap_repeats_boundary_words():
    doc = Document(doc_id="d1", text=" ".join(f"w{i}" for i in range(10)))
    chunks = chunk_document(doc, chunk_size=5, overlap=2)
    assert chunks[0].text == "w0 w1 w2 w3 w4"
    # the last 2 words of chunk 0 (w3, w4) reappear at the start of chunk 1
    assert chunks[1].text.startswith("w3 w4")


def test_chunk_document_empty_text_yields_no_chunks():
    assert chunk_document(Document(doc_id="empty", text=""), chunk_size=5) == []


def test_chunk_document_rejects_invalid_overlap():
    doc = Document(doc_id="d1", text="a b c")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=3, overlap=3)


def test_chunk_documents_preserves_document_order_and_ids():
    docs = [
        Document(doc_id="a", text="one two three"),
        Document(doc_id="b", text="four five six seven"),
    ]
    chunks = chunk_documents(docs, chunk_size=3, overlap=0)
    assert [c.chunk_id for c in chunks] == ["a#0", "b#0", "b#1"]
