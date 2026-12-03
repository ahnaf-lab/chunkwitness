import pytest

from chunkwitness.chunking import Chunk, chunk_documents
from chunkwitness.corpus import load_documents
from chunkwitness.eval import EvalReport, MissedChunk, QueryResult, run_eval
from chunkwitness.golden import load_golden_set
from chunkwitness.report import render_html_report
from chunkwitness.retrievers.bm25 import BM25Retriever


@pytest.fixture
def report_and_chunks():
    documents = load_documents("fixtures/corpus.json")
    chunks = chunk_documents(documents, chunk_size=15, overlap=3)
    golden_set = load_golden_set("fixtures/golden.json")
    retriever = BM25Retriever()
    report = run_eval(chunks, golden_set, retriever, k=3, retriever_name="bm25")
    return report, chunks


def test_html_report_includes_every_query_and_its_metrics(report_and_chunks):
    report, chunks = report_and_chunks
    out = render_html_report(report, chunks)

    assert "<!DOCTYPE html>" in out
    for qr in report.query_results:
        assert qr.query_id in out
        assert f"recall@k={qr.recall_at_k:.3f}" in out


def test_html_report_highlights_gold_chunk_in_ranked_list(report_and_chunks):
    report, chunks = report_and_chunks
    out = render_html_report(report, chunks)

    # q-refund-timing is a perfect hit: doc-billing#0 is gold and ranked #1.
    refund_section = out[out.index("q-refund-timing"):]
    gold_row = refund_section[:refund_section.index("</table>")]
    assert 'class="gold"' in gold_row
    assert "doc-billing#0" in gold_row


def test_html_report_shows_miss_rank_diagnostic_for_unretrieved_gold_chunk(report_and_chunks):
    report, chunks = report_and_chunks
    out = render_html_report(report, chunks)

    # q-lost-phone is missing doc-auth#3, which run_eval resolves as never
    # retrieved at all (see tests/test_eval_end_to_end.py).
    lost_phone_section = out[out.index("q-lost-phone"):]
    missed_block = lost_phone_section[:lost_phone_section.index("</section>")]
    assert "doc-auth#3" in missed_block
    assert "not retrieved at all" in missed_block


def test_html_report_escapes_chunk_and_query_text():
    chunks = [Chunk(chunk_id="c0", doc_id="d", text="<b>bold</b> & 'quoted'", word_start=0, word_end=3)]
    query_result = QueryResult(
        query_id="q0",
        query="<script>alert(1)</script>",
        ranked_chunk_ids=["c0"],
        recall_at_k=1.0,
        mrr=1.0,
        ndcg_at_k=1.0,
        missed=[MissedChunk(chunk_id="c0", grade=1, actual_rank=1)],
        gold_grades={"c0": 1},
    )
    report = EvalReport(k=1, retriever_name="fake", query_results=[query_result])

    out = render_html_report(report, chunks)

    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "<b>bold</b>" not in out
    assert "&lt;b&gt;bold&lt;/b&gt;" in out
