import json

import pytest

from chunkwitness.golden import load_golden_set


def test_load_golden_set_from_fixture():
    golden = load_golden_set("fixtures/golden.json")
    assert len(golden.queries) == 5
    first = golden.queries[0]
    assert first.query_id == "q-reset-password"
    assert first.relevance_grades() == {"doc-auth#0": 2, "doc-auth#1": 1}


def test_load_golden_set_defaults_grade_to_one(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({
        "queries": [
            {"id": "q1", "query": "hello", "relevant_chunks": [{"chunk_id": "c1"}]}
        ]
    }))
    golden = load_golden_set(path)
    assert golden.queries[0].relevance_grades() == {"c1": 1}


def test_load_golden_set_rejects_empty_relevant_chunks(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({
        "queries": [{"id": "q1", "query": "hello", "relevant_chunks": []}]
    }))
    with pytest.raises(ValueError):
        load_golden_set(path)


def test_load_golden_set_rejects_duplicate_query_ids(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({
        "queries": [
            {"id": "q1", "query": "a", "relevant_chunks": [{"chunk_id": "c1"}]},
            {"id": "q1", "query": "b", "relevant_chunks": [{"chunk_id": "c2"}]},
        ]
    }))
    with pytest.raises(ValueError):
        load_golden_set(path)
