import pytest

from chunkwitness.chunking import chunk_documents
from chunkwitness.corpus import load_documents
from chunkwitness.eval import run_eval
from chunkwitness.golden import load_golden_set
from chunkwitness.retrievers.bm25 import BM25Retriever


@pytest.fixture
def report():
    documents = load_documents("fixtures/corpus.json")
    chunks = chunk_documents(documents, chunk_size=15, overlap=3)
    golden_set = load_golden_set("fixtures/golden.json")
    retriever = BM25Retriever()
    return run_eval(chunks, golden_set, retriever, k=3, retriever_name="bm25")


def test_eval_covers_every_golden_query(report):
    assert {qr.query_id for qr in report.query_results} == {
        "q-reset-password",
        "q-refund-timing",
        "q-rate-limit",
        "q-lost-phone",
        "q-invoice-dispute",
    }


def test_eval_aggregate_metrics_on_fixture(report):
    assert report.mean_recall_at_k == pytest.approx(0.9)
    assert report.mean_mrr == pytest.approx(1.0)
    assert report.mean_ndcg_at_k == pytest.approx(0.9520375, rel=1e-5)


def test_eval_reports_the_missed_chunk_and_its_rank(report):
    lost_phone = next(qr for qr in report.query_results if qr.query_id == "q-lost-phone")
    assert lost_phone.recall_at_k == pytest.approx(0.5)
    assert len(lost_phone.missed) == 1
    assert lost_phone.missed[0].chunk_id == "doc-auth#3"
    assert lost_phone.missed[0].actual_rank is None  # never retrieved at all


def test_eval_perfect_query_has_no_missed_chunks(report):
    refund = next(qr for qr in report.query_results if qr.query_id == "q-refund-timing")
    assert refund.missed == []
    assert refund.ranked_chunk_ids[0] == "doc-billing#0"
