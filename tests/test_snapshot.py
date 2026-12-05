"""Golden-file (snapshot) tests that pin the rendered HTML report.

These run the full pipeline — fixed fixture corpus, fixed golden set, fixed
chunking and retriever parameters — and compare the rendered HTML byte for
byte against a checked-in snapshot under tests/snapshots/. Every retriever
here (BM25, the hashing embedding retriever, and their RRF hybrid) is a pure
function of its input text, so re-running the pipeline on the same fixtures
always reproduces the same bytes; there is no random seed to fix.

If a deliberate change to chunking, a retriever, or the report template
changes the output, regenerate the snapshot by running this file with
CHUNKWITNESS_UPDATE_SNAPSHOTS=1, inspecting the resulting diff, and
committing the updated snapshot alongside the change.
"""

import os
from pathlib import Path

import pytest

from chunkwitness.chunking import chunk_documents
from chunkwitness.corpus import load_documents
from chunkwitness.eval import run_eval
from chunkwitness.report import render_html_report
from chunkwitness.golden import load_golden_set
from chunkwitness.retrievers.bm25 import BM25Retriever
from chunkwitness.retrievers.embedding import EmbeddingRetriever
from chunkwitness.retrievers.hybrid import HybridRetriever

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
UPDATE_ENV_VAR = "CHUNKWITNESS_UPDATE_SNAPSHOTS"


def _load_fixture_chunks():
    documents = load_documents("fixtures/corpus.json")
    return chunk_documents(documents, chunk_size=15, overlap=3)


def _render_snapshot(retriever, retriever_name: str) -> str:
    chunks = _load_fixture_chunks()
    golden_set = load_golden_set("fixtures/golden.json")
    report = run_eval(chunks, golden_set, retriever, k=3, retriever_name=retriever_name)
    return render_html_report(report, chunks)


def _assert_matches_snapshot(actual: str, snapshot_name: str) -> None:
    path = SNAPSHOT_DIR / snapshot_name
    if os.environ.get(UPDATE_ENV_VAR) == "1":
        path.write_text(actual, encoding="utf-8")
        return
    expected = path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"HTML report no longer matches snapshot {path}; if this change is "
        f"intentional, regenerate it with {UPDATE_ENV_VAR}=1 pytest and "
        "review the diff before committing"
    )


def test_bm25_report_matches_snapshot():
    actual = _render_snapshot(BM25Retriever(), "bm25")
    _assert_matches_snapshot(actual, "bm25_report.html")


def test_hybrid_report_matches_snapshot():
    retriever = HybridRetriever(
        [BM25Retriever(), EmbeddingRetriever(dim=64)],
        rrf_k=60,
    )
    actual = _render_snapshot(retriever, "hybrid")
    _assert_matches_snapshot(actual, "hybrid_report.html")


def test_bm25_snapshot_is_stable_across_runs():
    """A second independent run of the same pipeline reproduces identical
    bytes, confirming there is no hidden non-determinism (e.g. dict/set
    ordering) for the snapshot tests above to accidentally pin."""
    first = _render_snapshot(BM25Retriever(), "bm25")
    second = _render_snapshot(BM25Retriever(), "bm25")
    assert first == second


if __name__ == "__main__":
    # Convenience entry point for regenerating snapshots directly:
    #   CHUNKWITNESS_UPDATE_SNAPSHOTS=1 python -m tests.test_snapshot
    os.environ.setdefault(UPDATE_ENV_VAR, "1")
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    _assert_matches_snapshot(_render_snapshot(BM25Retriever(), "bm25"), "bm25_report.html")
    _assert_matches_snapshot(
        _render_snapshot(
            HybridRetriever([BM25Retriever(), EmbeddingRetriever(dim=64)], rrf_k=60),
            "hybrid",
        ),
        "hybrid_report.html",
    )
    print(f"wrote snapshots to {SNAPSHOT_DIR}")
