"""Example retriever plugin used by tests and as a template for users.

A plugin file only needs to define something that looks like a Retriever
(an `index`/`retrieve` pair), either as a ready-made instance or as a
zero-argument factory that builds one.
"""


class ReverseAlphabeticalRetriever:
    """A deliberately simple retriever: ignores the query and always
    returns every indexed chunk in reverse chunk-id order. Exists only to
    prove the plugin loader can load and drive an arbitrary user class.
    """

    def __init__(self):
        self._chunk_ids: list[str] = []

    def index(self, chunks) -> None:
        self._chunk_ids = sorted((c.chunk_id for c in chunks), reverse=True)

    def retrieve(self, query: str, k: int):
        from chunkwitness.retrievers.base import RetrievedChunk

        return [
            RetrievedChunk(chunk_id=cid, score=float(len(self._chunk_ids) - i))
            for i, cid in enumerate(self._chunk_ids[:k])
        ]


def build_retriever():
    """Factory form: --retriever-plugin can point at this instead of the
    class directly.
    """
    return ReverseAlphabeticalRetriever()


# Instance form: --retriever-plugin can also point directly at an
# already-built instance.
retriever_instance = ReverseAlphabeticalRetriever()
