"""Example embedding-function plugin used by tests and as a template for
users who want to plug in a real embedding model.

A plugin file for `--embedding-fn` only needs to define a callable that maps
a string to a fixed-length numeric vector; chunkwitness takes care of
normalizing it and ranking by cosine similarity.
"""

_VOCAB = ("cat", "dog", "mat", "bark", "pet")


def embed(text: str) -> list[float]:
    """A tiny deterministic bag-of-words vector over a fixed vocabulary."""
    words = text.lower().split()
    return [float(words.count(term)) for term in _VOCAB]
