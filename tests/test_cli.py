import json

from chunkwitness.cli import main


def test_cli_eval_json_output_on_fixture(capsys):
    exit_code = main([
        "eval",
        "--corpus", "fixtures/corpus.json",
        "--golden", "fixtures/golden.json",
        "--retriever", "bm25",
        "--k", "3",
        "--chunk-size", "15",
        "--chunk-overlap", "3",
        "--json",
    ])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["retriever"] == "bm25"
    assert len(payload["queries"]) == 5
    assert payload["mean_mrr"] == 1.0


def test_cli_eval_embedding_retriever_on_fixture(capsys):
    exit_code = main([
        "eval",
        "--corpus", "fixtures/corpus.json",
        "--golden", "fixtures/golden.json",
        "--retriever", "embedding",
        "--k", "3",
        "--chunk-size", "15",
        "--chunk-overlap", "3",
        "--json",
    ])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["retriever"] == "embedding"
    assert len(payload["queries"]) == 5


def test_cli_eval_hybrid_retriever_on_fixture(capsys):
    exit_code = main([
        "eval",
        "--corpus", "fixtures/corpus.json",
        "--golden", "fixtures/golden.json",
        "--retriever", "hybrid",
        "--k", "3",
        "--chunk-size", "15",
        "--chunk-overlap", "3",
        "--json",
    ])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["retriever"] == "hybrid"
    assert len(payload["queries"]) == 5


def test_cli_eval_missing_corpus_file_reports_error(capsys):
    exit_code = main([
        "eval",
        "--corpus", "fixtures/does-not-exist.json",
        "--golden", "fixtures/golden.json",
    ])
    assert exit_code == 1
    assert "error:" in capsys.readouterr().err
