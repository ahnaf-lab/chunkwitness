"""Defines and loads the golden-set format: queries with expected gold chunks.

A golden set is a JSON object::

    {
      "queries": [
        {
          "id": "q1",
          "query": "How do I reset my password?",
          "relevant_chunks": [
            {"chunk_id": "doc-auth#0", "grade": 2},
            {"chunk_id": "doc-auth#1", "grade": 1}
          ]
        }
      ]
    }

``grade`` is an optional relevance grade used for nDCG (defaults to 1, i.e.
binary relevance). ``chunk_id`` must match the id a retriever produced for a
chunk from the corpus, which in turn is derived from how the corpus was
chunked (see :mod:`chunkwitness.chunking`).
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RelevantChunk:
    chunk_id: str
    grade: int


@dataclass(frozen=True)
class GoldenQuery:
    query_id: str
    query: str
    relevant_chunks: tuple[RelevantChunk, ...]

    def relevance_grades(self) -> dict[str, int]:
        """Map each gold chunk id to its relevance grade."""
        return {rc.chunk_id: rc.grade for rc in self.relevant_chunks}


@dataclass(frozen=True)
class GoldenSet:
    queries: tuple[GoldenQuery, ...]


def load_golden_set(path: str | Path) -> GoldenSet:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_queries = data.get("queries") if isinstance(data, dict) else None
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError(f"golden set {path} must contain a non-empty 'queries' list")

    queries = []
    seen_ids: set[str] = set()
    for i, raw in enumerate(raw_queries):
        for field in ("id", "query", "relevant_chunks"):
            if field not in raw:
                raise ValueError(f"golden query {i} in {path} is missing '{field}'")
        query_id = raw["id"]
        if query_id in seen_ids:
            raise ValueError(f"duplicate golden query id '{query_id}' in {path}")
        if not raw["relevant_chunks"]:
            raise ValueError(f"golden query '{query_id}' in {path} has no relevant_chunks")
        seen_ids.add(query_id)
        relevant_chunks = tuple(
            RelevantChunk(chunk_id=rc["chunk_id"], grade=int(rc.get("grade", 1)))
            for rc in raw["relevant_chunks"]
        )
        queries.append(GoldenQuery(query_id=query_id, query=raw["query"], relevant_chunks=relevant_chunks))
    return GoldenSet(queries=tuple(queries))
