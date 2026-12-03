"""Common retriever interface every retriever implementation must satisfy."""

from dataclasses import dataclass
from typing import Protocol

from ..chunking import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    score: float


class Retriever(Protocol):
    def index(self, chunks: list[Chunk]) -> None:
        """Build whatever internal structures are needed to search `chunks`."""

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return up to `k` chunks ranked by descending relevance to `query`."""
