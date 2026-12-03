# chunkwitness

A CLI eval harness for RAG retrieval pipelines. Feed it a corpus and a golden
set of queries with their expected source chunks, point it at a retriever,
and it scores the retriever with recall@k, MRR, and nDCG — reporting exactly
which gold chunk was missed on each query and where it actually ranked.

This is an early milestone: the golden-set format, a from-scratch chunker,
and a from-scratch BM25 retriever are implemented and run end to end on a
fixture corpus. Embedding-based retrieval, hybrid fusion, and the HTML report
are not built yet.

## Install

Requires Python 3.9+. No third-party dependencies.

```sh
pip install -e .
```

This installs the `chunkwitness` console command via the package's own
`pyproject.toml`.

## Usage

Run a retriever against a golden set:

```sh
chunkwitness eval \
  --corpus fixtures/corpus.json \
  --golden fixtures/golden.json \
  --retriever bm25 \
  --k 3 \
  --chunk-size 15 \
  --chunk-overlap 3
```

This loads the raw documents in `fixtures/corpus.json`, splits them into
chunks, indexes those chunks with the chosen retriever, runs every query in
`fixtures/golden.json` against the index, and prints per-query and aggregate
recall@k / MRR / nDCG@k, plus any gold chunk that fell outside the top `k`
(and the rank it actually landed at, or "not retrieved at all").

Add `--json` to get the same report as structured JSON instead of text.

### Corpus format

A JSON list of whole documents:

```json
[
  {"doc_id": "doc-auth", "text": "To reset your password ..."}
]
```

### Golden-set format

A JSON object naming, for each query, the chunk ids a retriever is expected
to surface and an optional relevance grade (used for nDCG; defaults to 1):

```json
{
  "queries": [
    {
      "id": "q-reset-password",
      "query": "How do I reset my forgotten password?",
      "relevant_chunks": [
        {"chunk_id": "doc-auth#0", "grade": 2},
        {"chunk_id": "doc-auth#1", "grade": 1}
      ]
    }
  ]
}
```

Chunk ids follow `f"{doc_id}#{index}"` in document order, which is what the
chunker in `src/chunkwitness/chunking.py` produces for a given
`--chunk-size` / `--chunk-overlap`, so a golden set stays valid as long as
those two values don't change.

Run the test suite with:

```sh
pip install pytest
pytest
```

## Status

Built autonomously, one milestone at a time. Each milestone is only kept if
its test suite passes; nothing here is hand-verified beyond that gate.

## What this demonstrates

- **Chunking** (retrieval-augmented generation): `src/chunkwitness/chunking.py`,
  `chunk_document` — splits raw documents into fixed-size, overlapping word
  windows and assigns each window a stable chunk id.
- **Retrieval quality** (retrieval-augmented generation): `src/chunkwitness/retrievers/bm25.py`,
  `BM25Retriever` — a from-scratch Okapi BM25 lexical ranker (term frequency,
  inverse document frequency, document-length normalization) used to measure
  how well a retrieval strategy surfaces the right chunks.
- **Eval harnesses and regression suites** (LLM evaluation): `src/chunkwitness/eval.py`,
  `run_eval`, together with the golden-set format in `src/chunkwitness/golden.py`
  — a fixed corpus plus a hand-authored set of expected chunks per query acts
  as a regression suite: any retriever change that regresses recall, MRR, or
  nDCG on `fixtures/golden.json` shows up immediately.
- **Metrics** (LLM evaluation): `src/chunkwitness/metrics.py` — recall@k,
  MRR, and nDCG@k implemented directly against the golden-set relevance
  grades, with `tests/test_metrics.py` checking each one against
  hand-computed values.

Embeddings and vector search (indexing, similarity, ANN, embedding
evaluation) and LLM-as-judge evaluation are planned for later milestones and
are not implemented yet; the retriever interface in
`src/chunkwitness/retrievers/base.py` is written so an embedding-based
retriever can be added without changing the eval harness itself.
