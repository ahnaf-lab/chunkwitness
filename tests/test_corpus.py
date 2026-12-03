import json

import pytest

from chunkwitness.corpus import load_documents


def test_load_documents_from_fixture():
    docs = load_documents("fixtures/corpus.json")
    assert [d.doc_id for d in docs] == ["doc-auth", "doc-billing", "doc-api"]
    assert "password" in docs[0].text


def test_load_documents_rejects_duplicate_doc_ids(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps([
        {"doc_id": "d1", "text": "a"},
        {"doc_id": "d1", "text": "b"},
    ]))
    with pytest.raises(ValueError):
        load_documents(path)


def test_load_documents_rejects_missing_field(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps([{"doc_id": "d1"}]))
    with pytest.raises(ValueError):
        load_documents(path)
