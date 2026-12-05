# chunkwitness

A CLI eval harness for RAG retrieval pipelines. Feed it a corpus and a golden
set of queries with their expected source chunks, point it at a retriever,
and it scores the retriever with recall@k, MRR, and nDCG — reporting exactly
which gold chunk was missed on each query and where it actually ranked.

This is an early milestone: the golden-set format, a from-scratch chunker,
a from-scratch BM25 retriever, a from-scratch hashing-based embedding
retriever, hybrid rank fusion of the two, a pluggable retriever/embedding
adapter hook, an HTML miss report, and golden-file snapshot tests pinning
that report's output are implemented and run end to end on a fixture
corpus.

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

Add `--html report.html` to also write a self-contained HTML report (no
external assets, nothing fetched over the network) to that path. For every
query it shows the ranked list of chunks the retriever actually returned,
highlighting every gold chunk by its relevance grade, and for any gold chunk
that fell outside the top `k` it shows a miss-rank diagnostic: the rank it
actually landed at, or that it was never retrieved at all.

### Retrievers

`--retriever` selects one of three from-scratch implementations, or one of
two adapter hooks for user-supplied code (see the next section):

- `bm25` (default) — lexical Okapi BM25, in `src/chunkwitness/retrievers/bm25.py`.
- `embedding` — a hashing-based embedding cosine retriever, in
  `src/chunkwitness/retrievers/embedding.py`. Every chunk and query is hashed
  into a fixed-size dense vector (the "hashing trick"; no external model or
  training step) and ranked by cosine similarity. `--embedding-dim` controls
  the vector dimension (default 256).
- `hybrid` — fuses the `bm25` and `embedding` rankings with Reciprocal Rank
  Fusion, in `src/chunkwitness/retrievers/hybrid.py`. BM25 scores and cosine
  similarities aren't on comparable scales, so the fusion combines each
  chunk's *rank* in each list rather than its raw score. `--rrf-k` controls
  the fusion's rank-damping constant (default 60).

```sh
chunkwitness eval --corpus fixtures/corpus.json --golden fixtures/golden.json \
  --retriever hybrid --k 3 --chunk-size 15 --chunk-overlap 3 --embedding-dim 256
```

### Plugging in your own retriever or embedding function

Two more `--retriever` choices load user code at runtime instead of one of
the three built-ins, so you can evaluate a real embedding model or a custom
retrieval strategy against the same golden set and metrics without touching
this package:

- `plugin` — loads a complete custom retriever via `--retriever-plugin
  SPEC`. `SPEC` is `module.path:attr` (a dotted, importable module) or
  `/path/to/file.py:attr` (a standalone script, loaded without installing
  it). `attr` may be a retriever class, a zero-argument factory function, or
  an already-built instance — anything that ends up exposing `index(chunks)`
  and `retrieve(query, k)` (see `src/chunkwitness/retrievers/base.py`).
- `embedding-fn` — loads a single `embed(text) -> vector` function via
  `--embedding-fn SPEC` (same `module.path:attr` / file-path syntax) and
  wraps it with `FunctionEmbeddingRetriever`
  (`src/chunkwitness/retrievers/adapter.py`), which handles normalization,
  cosine-similarity ranking, and the `k` cutoff so a plugin only has to
  supply the vectors.

```sh
chunkwitness eval --corpus fixtures/corpus.json --golden fixtures/golden.json \
  --retriever plugin \
  --retriever-plugin fixtures/plugins/custom_retriever.py:build_retriever \
  --k 3 --chunk-size 15 --chunk-overlap 3

chunkwitness eval --corpus fixtures/corpus.json --golden fixtures/golden.json \
  --retriever embedding-fn \
  --embedding-fn fixtures/plugins/custom_embedding.py:embed \
  --k 3 --chunk-size 15 --chunk-overlap 3
```

`fixtures/plugins/custom_retriever.py` and `fixtures/plugins/custom_embedding.py`
are minimal worked examples of each plugin shape. The loader
(`src/chunkwitness/retrievers/plugin.py`) only ever imports a module or
executes a `.py` file you named on the command line — it never calls
`eval`/`exec` on data from the corpus, golden set, or query text.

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

### Snapshot tests

`tests/test_snapshot.py` pins the rendered HTML report for the fixture
corpus and golden set against checked-in golden files under
`tests/snapshots/` (one for the `bm25` retriever, one for the `hybrid`
retriever). Every retriever in this project is a pure, deterministic
function of its input text — BM25 has no randomness, and the hashing
embedding retriever hashes tokens instead of sampling them — so re-running
the pipeline on the same fixtures always reproduces the exact same bytes.
If a future change to chunking, a retriever, or the report template alters
the output on purpose, regenerate the snapshots and review the diff before
committing:

```sh
CHUNKWITNESS_UPDATE_SNAPSHOTS=1 pytest tests/test_snapshot.py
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
  grades, each rejecting a non-positive `k` or an empty gold set rather than
  silently misbehaving (plain slicing on a negative `k` would otherwise trim
  from the wrong end). `tests/test_metrics.py` checks each metric against
  hand-computed values, including tie-breaking and truncation edge cases.
- **Embeddings and vector search**: `src/chunkwitness/retrievers/embedding.py`,
  `embed` and `EmbeddingRetriever` — a from-scratch hashing-based embedding
  (the "hashing trick": tokens hashed into a fixed-size vector with a hashed
  sign bit, then L2-normalized) with cosine-similarity search over the
  resulting vectors, no pretrained model required.
- **Hybrid search / reranking** (retrieval-augmented generation):
  `src/chunkwitness/retrievers/hybrid.py`, `HybridRetriever` — fuses the
  lexical BM25 ranking and the embedding cosine ranking with Reciprocal Rank
  Fusion, combining two retrieval signals that live on incomparable score
  scales.
- **Eval harness reporting** (LLM evaluation): `src/chunkwitness/report.py`,
  `render_html_report` — turns an `EvalReport` into a self-contained HTML
  page with the per-query ranked list (gold chunks highlighted by relevance
  grade) and a miss-rank diagnostic for every gold chunk that fell outside
  `k`, so a regression is traceable to the exact query and rank it happened
  at, not just an aggregate score drop.

- **Embedding evaluation / pluggable retrieval** (embeddings and vector
  search): `src/chunkwitness/retrievers/plugin.py`, `load_retriever` and
  `load_embedding_fn`, together with the adapter in
  `src/chunkwitness/retrievers/adapter.py`,
  `FunctionEmbeddingRetriever` — an adapter hook that loads a user-supplied
  retriever class/factory/instance, or a plain `embed(text) -> vector`
  function, from a dotted module path or a standalone `.py` file named on
  the command line (`--retriever-plugin` / `--embedding-fn`), so a real
  embedding model can be evaluated with the same golden set and metrics
  without editing this package. `tests/test_plugin.py` and
  `tests/test_adapter.py` exercise both the loader's success and error paths
  against the worked examples in `fixtures/plugins/`.

- **Regression suites** (LLM evaluation): `tests/test_snapshot.py` — golden-file
  tests that pin the full rendered HTML report (`render_html_report`) for a
  fixed fixture corpus, golden set, and chunking/retriever configuration, so
  any unintended change to chunking, a retriever's ranking, or the report
  template is caught as a byte-for-byte diff instead of silently shipping.

LLM-as-judge evaluation is planned for a later milestone and is not
implemented yet; the retriever interface in
`src/chunkwitness/retrievers/base.py` is written so any retriever satisfying
`index`/`retrieve` — lexical, embedding, hybrid, user-plugged, or
otherwise — plugs into the same eval harness and CLI unchanged.
