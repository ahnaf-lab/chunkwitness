"""Splits raw documents into fixed-size, optionally overlapping word windows.

This is the chunking strategy that turns a corpus of whole documents into the
retrieval units (chunks) that a golden set points at and a retriever indexes.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    word_start: int
    word_end: int


def chunk_document(doc: Document, chunk_size: int, overlap: int = 0) -> list[Chunk]:
    """Split one document into word-count windows.

    Chunk ids are deterministic: ``f"{doc_id}#{index}"`` in document order, so
    a golden set authored against a given (chunk_size, overlap) pair keeps
    stable chunk ids across runs.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = doc.text.split()
    if not words:
        return []

    chunks = []
    step = chunk_size - overlap
    index = 0
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{index}",
                doc_id=doc.doc_id,
                text=" ".join(words[start:end]),
                word_start=start,
                word_end=end,
            )
        )
        index += 1
        if end == len(words):
            break
        start += step
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int, overlap: int = 0) -> list[Chunk]:
    """Chunk every document in a corpus, preserving document order."""
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, chunk_size, overlap))
    return chunks
