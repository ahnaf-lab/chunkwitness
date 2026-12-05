"""Command-line entry point: `chunkwitness eval ...`."""

import argparse
import json
import sys

from .chunking import chunk_documents
from .corpus import load_documents
from .eval import EvalReport, run_eval
from .golden import load_golden_set
from .report import render_html_report
from .retrievers.adapter import FunctionEmbeddingRetriever
from .retrievers.bm25 import BM25Retriever
from .retrievers.embedding import EmbeddingRetriever
from .retrievers.hybrid import HybridRetriever
from .retrievers.plugin import load_embedding_fn, load_retriever


def _build_bm25(args: argparse.Namespace):
    return BM25Retriever()


def _build_embedding(args: argparse.Namespace):
    return EmbeddingRetriever(dim=args.embedding_dim)


def _build_hybrid(args: argparse.Namespace):
    return HybridRetriever(
        [BM25Retriever(), EmbeddingRetriever(dim=args.embedding_dim)],
        rrf_k=args.rrf_k,
    )


def _build_plugin(args: argparse.Namespace):
    if not args.retriever_plugin:
        raise ValueError("--retriever plugin requires --retriever-plugin MODULE_OR_PATH:ATTR")
    return load_retriever(args.retriever_plugin)


def _build_embedding_fn(args: argparse.Namespace):
    if not args.embedding_fn:
        raise ValueError("--retriever embedding-fn requires --embedding-fn MODULE_OR_PATH:ATTR")
    embed_fn = load_embedding_fn(args.embedding_fn)
    return FunctionEmbeddingRetriever(embed_fn)


RETRIEVER_FACTORIES = {
    "bm25": _build_bm25,
    "embedding": _build_embedding,
    "hybrid": _build_hybrid,
    "plugin": _build_plugin,
    "embedding-fn": _build_embedding_fn,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chunkwitness",
        description="Eval harness for RAG retrieval pipelines",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="run a retriever against a golden set")
    eval_parser.add_argument("--corpus", required=True, help="path to a corpus JSON file")
    eval_parser.add_argument("--golden", required=True, help="path to a golden set JSON file")
    eval_parser.add_argument("--retriever", choices=sorted(RETRIEVER_FACTORIES), default="bm25")
    eval_parser.add_argument("--k", type=int, default=5, help="cutoff for recall@k and nDCG@k")
    eval_parser.add_argument("--chunk-size", type=int, default=120, help="chunk size in words")
    eval_parser.add_argument("--chunk-overlap", type=int, default=0, help="chunk overlap in words")
    eval_parser.add_argument(
        "--embedding-dim", type=int, default=256,
        help="vector dimension for the hashing embedding retriever (and hybrid's embedding half)",
    )
    eval_parser.add_argument(
        "--rrf-k", type=int, default=60,
        help="reciprocal rank fusion smoothing constant for the hybrid retriever",
    )
    eval_parser.add_argument(
        "--retriever-plugin", metavar="SPEC",
        help=(
            "for --retriever plugin: load a user-supplied retriever from "
            "'module.path:attr' or '/path/to/file.py:attr', where attr is a "
            "retriever instance or a zero-argument factory returning one"
        ),
    )
    eval_parser.add_argument(
        "--embedding-fn", metavar="SPEC",
        help=(
            "for --retriever embedding-fn: load a user-supplied "
            "embed(text) -> vector function from 'module.path:attr' or "
            "'/path/to/file.py:attr', ranked by cosine similarity"
        ),
    )
    eval_parser.add_argument("--json", action="store_true", help="emit JSON instead of a text report")
    eval_parser.add_argument(
        "--html", metavar="PATH",
        help="write a self-contained HTML miss report to PATH, in addition to the text/JSON report",
    )
    return parser


def _report_to_dict(report: EvalReport) -> dict:
    return {
        "retriever": report.retriever_name,
        "k": report.k,
        "mean_recall_at_k": report.mean_recall_at_k,
        "mean_mrr": report.mean_mrr,
        "mean_ndcg_at_k": report.mean_ndcg_at_k,
        "queries": [
            {
                "query_id": qr.query_id,
                "query": qr.query,
                "recall_at_k": qr.recall_at_k,
                "mrr": qr.mrr,
                "ndcg_at_k": qr.ndcg_at_k,
                "ranked_chunk_ids": qr.ranked_chunk_ids,
                "missed": [
                    {"chunk_id": m.chunk_id, "grade": m.grade, "actual_rank": m.actual_rank}
                    for m in qr.missed
                ],
            }
            for qr in report.query_results
        ],
    }


def _print_text_report(report: EvalReport) -> None:
    print(f"retriever={report.retriever_name} k={report.k} queries={len(report.query_results)}")
    print(f"mean recall@{report.k}: {report.mean_recall_at_k:.3f}")
    print(f"mean MRR:        {report.mean_mrr:.3f}")
    print(f"mean nDCG@{report.k}:   {report.mean_ndcg_at_k:.3f}")
    print()
    for qr in report.query_results:
        print(f"[{qr.query_id}] {qr.query!r}")
        print(f"  recall@{report.k}={qr.recall_at_k:.3f} mrr={qr.mrr:.3f} ndcg@{report.k}={qr.ndcg_at_k:.3f}")
        for m in qr.missed:
            where = f"rank {m.actual_rank}" if m.actual_rank is not None else "not retrieved at all"
            print(f"  missed gold chunk {m.chunk_id} (grade={m.grade}): {where}")


def run_eval_command(args: argparse.Namespace) -> int:
    documents = load_documents(args.corpus)
    chunks = chunk_documents(documents, chunk_size=args.chunk_size, overlap=args.chunk_overlap)
    golden_set = load_golden_set(args.golden)
    retriever = RETRIEVER_FACTORIES[args.retriever](args)
    report = run_eval(chunks, golden_set, retriever, k=args.k, retriever_name=args.retriever)

    if args.json:
        print(json.dumps(_report_to_dict(report), indent=2))
    else:
        _print_text_report(report)

    if args.html:
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(render_html_report(report, chunks))
        print(f"wrote HTML report to {args.html}", file=sys.stderr)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "eval":
            return run_eval_command(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
