"""Loads a corpus of raw documents from a JSON fixture file."""

import json
from pathlib import Path

from .chunking import Document


def load_documents(path: str | Path) -> list[Document]:
    """Load a corpus file: a JSON list of ``{"doc_id": ..., "text": ...}`` objects."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"corpus file {path} must contain a JSON list of documents")

    documents = []
    seen_ids: set[str] = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict) or "doc_id" not in entry or "text" not in entry:
            raise ValueError(f"corpus entry {i} in {path} must have 'doc_id' and 'text'")
        doc_id = entry["doc_id"]
        if doc_id in seen_ids:
            raise ValueError(f"duplicate doc_id '{doc_id}' in {path}")
        seen_ids.add(doc_id)
        documents.append(Document(doc_id=doc_id, text=entry["text"]))
    return documents
