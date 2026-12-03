"""Renders an EvalReport as a self-contained HTML page.

For each query this shows the ranked list of chunks the retriever actually
produced, with every gold chunk highlighted by its relevance grade, plus a
miss-rank diagnostic for any gold chunk that fell outside the top k: where it
actually ranked, or that it was never retrieved at all.
"""

import html as _html

from .chunking import Chunk
from .eval import EvalReport, MissedChunk, QueryResult

_PAGE_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>chunkwitness report: {retriever}</title>
<style>
{css}
</style>
</head>
<body>
<h1>chunkwitness report</h1>
<p class="summary">
  retriever=<strong>{retriever}</strong> k=<strong>{k}</strong>
  queries=<strong>{num_queries}</strong>
</p>
<table class="aggregate">
  <tr><th>mean recall@{k}</th><th>mean MRR</th><th>mean nDCG@{k}</th></tr>
  <tr><td>{mean_recall}</td><td>{mean_mrr}</td><td>{mean_ndcg}</td></tr>
</table>
{sections}
</body>
</html>
"""

_CSS = """\
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2rem; color: #1a1a1a; }
h1 { font-size: 1.4rem; }
h2 { font-size: 1.1rem; margin-top: 2rem; }
h3 { font-size: 0.95rem; margin-top: 1rem; }
table { border-collapse: collapse; margin: 0.5rem 0; width: 100%; }
th, td { border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: left; font-size: 0.9rem; }
table.aggregate { max-width: 32rem; }
tr.gold { background: #e4f6e0; }
tr.gold td.rank { font-weight: bold; }
.grade { color: #2a7a2a; font-weight: bold; }
.missed { background: #fdeceb; border: 1px solid #e7b3ad; border-radius: 4px; padding: 0.5rem 0.75rem; margin: 0.4rem 0; }
.missed .rank { font-weight: bold; }
.metrics { color: #555; font-size: 0.9rem; }
.query-text { font-style: italic; }
"""


def render_html_report(report: EvalReport, chunks: list[Chunk]) -> str:
    """Render `report` as a self-contained HTML document (no external assets).

    `chunks` must be the same chunk list the retriever was indexed with; it
    supplies the chunk text shown alongside each ranked and missed chunk id.
    """
    chunk_text = {c.chunk_id: c.text for c in chunks}
    sections = "\n".join(_render_query_section(qr, chunk_text) for qr in report.query_results)
    return _PAGE_TEMPLATE.format(
        retriever=_html.escape(report.retriever_name),
        k=report.k,
        num_queries=len(report.query_results),
        mean_recall=f"{report.mean_recall_at_k:.3f}",
        mean_mrr=f"{report.mean_mrr:.3f}",
        mean_ndcg=f"{report.mean_ndcg_at_k:.3f}",
        sections=sections,
        css=_CSS,
    )


def _render_query_section(qr: QueryResult, chunk_text: dict[str, str]) -> str:
    rows = "\n".join(
        _render_rank_row(rank, chunk_id, qr, chunk_text)
        for rank, chunk_id in enumerate(qr.ranked_chunk_ids, start=1)
    )
    missed = "\n".join(_render_missed(m, chunk_text) for m in qr.missed)
    if not missed:
        missed = '  <p class="metrics">no missed gold chunks</p>'
    return f"""
<section class="query">
  <h2>[{_html.escape(qr.query_id)}] <span class="query-text">{_html.escape(qr.query)}</span></h2>
  <p class="metrics">recall@k={qr.recall_at_k:.3f} mrr={qr.mrr:.3f} ndcg@k={qr.ndcg_at_k:.3f}</p>
  <table class="ranked">
    <tr><th>rank</th><th>chunk id</th><th>text</th><th>gold grade</th></tr>
{rows}
  </table>
  <h3>Missed gold chunks</h3>
{missed}
</section>
"""


def _render_rank_row(rank: int, chunk_id: str, qr: QueryResult, chunk_text: dict[str, str]) -> str:
    grade = qr.gold_grades.get(chunk_id)
    row_class = ' class="gold"' if grade is not None else ""
    grade_cell = f'<span class="grade">{grade}</span>' if grade is not None else ""
    text = _html.escape(chunk_text.get(chunk_id, ""))
    return (
        f'    <tr{row_class}><td class="rank">{rank}</td>'
        f"<td>{_html.escape(chunk_id)}</td><td>{text}</td><td>{grade_cell}</td></tr>"
    )


def _render_missed(m: MissedChunk, chunk_text: dict[str, str]) -> str:
    where = (
        f'ranked <span class="rank">{m.actual_rank}</span>'
        if m.actual_rank is not None
        else "not retrieved at all"
    )
    text = _html.escape(chunk_text.get(m.chunk_id, ""))
    return (
        f'  <div class="missed">missed <strong>{_html.escape(m.chunk_id)}</strong> '
        f'(grade={m.grade}): {where} &mdash; "{text}"</div>'
    )
