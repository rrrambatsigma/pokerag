"""Retrieval metrics for multi-document, span-anchored gold qrels.

The historical metric names are kept:

* ``doc_recall``, ``doc_mrr``, ``doc_ndcg`` count a document as relevant if it
  has at least one gold span with level 1 or 2. ``doc_ndcg`` is binary.
* ``span_hit`` and ``span_mrr`` use minimal character overlap.

Corrected and newly defined metrics are versioned explicitly:

* ``doc_precision@k`` uses ``k`` as the denominator, even when fewer than ``k``
  hits exist. Repeated chunks from one document are deduplicated.
* ``doc_ndcg_graded@k`` uses a document grade equal to the maximum level of its
  gold spans. Gain is ``2**level - 1``.
* ``span_overlap@k`` is the mean fraction of each gold span covered by the union
  of retrieved hit intervals. ``span_cover@k`` is the fraction of gold spans
  whose characters are fully covered.
* ``span_hit`` is not complete evidence coverage. One overlapping character is
  enough for the historical ``span_hit`` definition.
"""

from __future__ import annotations

from tqdm.auto import tqdm

import math
from collections.abc import Sequence
from typing import Iterable

from pokerag.eval.qrels import GoldQuery
from pokerag.retrieval.types import Hit

METRICS = (
    "doc_recall",
    "doc_precision",
    "doc_mrr",
    "doc_ndcg",
    "doc_ndcg_graded",
    "span_hit",
    "span_overlap",
    "span_cover",
    "span_mrr",
)
METRIC_VERSION = "v2"


def overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _coverage(span: tuple[int, int], intervals: Sequence[tuple[int, int]]) -> float:
    start, end = span
    if end <= start:
        return 0.0
    covered = 0
    for left, right in intervals:
        covered += max(0, min(end, right) - max(start, left))
    return min(1.0, covered / (end - start))


def _doc_levels(gold: GoldQuery) -> dict[str, int]:
    """Document grade is the maximum graded span; documented aggregation."""
    levels: dict[str, int] = {}
    for doc in gold.gold:
        levels[doc.doc_id] = max((span.level for span in doc.spans), default=0)
    return levels


def score_query(hits: Sequence[Hit], gold: GoldQuery, ks: Iterable[int]) -> dict[str, float]:
    """Score one ranked list against one gold record at every cut-off."""
    gold_docs = {doc.doc_id: doc for doc in gold.gold}
    if not gold_docs:
        raise ValueError(f"{gold.query_id}: gold kosong")

    ordered: list[Hit] = []
    seen_chunks: set[str] = set()
    for hit in sorted(hits, key=lambda item: item.rank):
        if hit.chunk_id in seen_chunks:
            continue
        seen_chunks.add(hit.chunk_id)
        ordered.append(hit)

    grades = _doc_levels(gold)
    doc_first: dict[str, int] = {}
    span_first: dict[str, int] = {}
    first_span_rank: int | None = None
    intervals_by_doc: dict[str, list[tuple[int, int, int]]] = {}
    for hit in ordered:
        doc = gold_docs.get(hit.doc_id)
        if doc is None:
            continue
        doc_first.setdefault(hit.doc_id, hit.rank)
        intervals_by_doc.setdefault(hit.doc_id, []).append((hit.rank, hit.char_start, hit.char_end))
        if any(overlaps(hit.char_start, hit.char_end, span.start, span.end) for span in doc.spans):
            span_first.setdefault(hit.doc_id, hit.rank)
            if first_span_rank is None:
                first_span_rank = hit.rank

    n_gold = len(gold_docs)
    scores: dict[str, float] = {}
    for k in sorted({int(value) for value in ks}):
        found = {doc_id for doc_id, rank in doc_first.items() if rank <= k}
        doc_rank = min(doc_first.values(), default=None)

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for doc_id, rank in doc_first.items()
            if rank <= k
        )
        ideal = sum(
            1.0 / math.log2(index + 1) for index in range(1, min(n_gold, k) + 1)
        )
        graded_dcg = sum(
            (2 ** grades[doc_id] - 1) / math.log2(rank + 1)
            for doc_id, rank in doc_first.items()
            if rank <= k and grades.get(doc_id, 0) > 0
        )
        ideal_grades = sorted(
            (grades[doc_id] for doc_id in gold_docs if grades.get(doc_id, 0) > 0),
            reverse=True,
        )[:k]
        graded_ideal = sum(
            (2 ** level - 1) / math.log2(index + 1)
            for index, level in enumerate(ideal_grades, start=1)
        )

        scores[f"doc_recall@{k}"] = len(found) / n_gold
        scores[f"doc_precision@{k}"] = len(found) / k
        scores[f"doc_mrr@{k}"] = (
            1.0 / doc_rank if doc_rank is not None and doc_rank <= k else 0.0
        )
        scores[f"doc_ndcg@{k}"] = dcg / ideal if ideal else 0.0
        scores[f"doc_ndcg_graded@{k}"] = graded_dcg / graded_ideal if graded_ideal else 0.0
        coverage_values: list[float] = []
        for doc in gold.gold:
            intervals = _merge(
                (start, end)
                for rank, start, end in intervals_by_doc.get(doc.doc_id, [])
                if rank <= k
            )
            for span in doc.spans:
                coverage_values.append(_coverage((span.start, span.end), intervals))
        scores[f"span_hit@{k}"] = (
            sum(1 for rank in span_first.values() if rank <= k) / n_gold
        )
        scores[f"span_overlap@{k}"] = (
            sum(coverage_values) / len(coverage_values) if coverage_values else 0.0
        )
        scores[f"span_cover@{k}"] = (
            sum(1 for value in coverage_values if value >= 1.0) / len(coverage_values)
            if coverage_values
            else 0.0
        )
        scores[f"span_mrr@{k}"] = (
            1.0 / first_span_rank
            if first_span_rank is not None and first_span_rank <= k
            else 0.0
        )
    return scores


def _mean(rows: Sequence[dict], keys: Sequence[str]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in keys}
    return {
        key: sum(row["scores"][key] for row in rows) / len(rows) for key in keys
    }


def evaluate_gold(
    retriever,
    golds: Sequence[GoldQuery],
    *,
    modes: Sequence[str],
    ks: Sequence[int],
    slices: Sequence[str] | None = None,
    rerank=None,
    rerank_candidates: int | None = None,
    candidate_k: int | None = None,
    progress: bool = False,
) -> dict:
    """Run answerable queries in every mode and aggregate overall and per slice.

    ``rerank`` is an optional callable ``(query, hits, top_k) -> hits``. The
    candidate depth must be explicitly at least the cut-off; when reranking is
    requested the default is ``max(k, rerank_candidates or k)``.
    """
    cuts = sorted({int(k) for k in ks})
    if not cuts or cuts[0] < 1:
        raise ValueError("ks harus berisi angka >= 1")
    depth = cuts[-1]
    search_depth = max(depth, candidate_k or depth, rerank_candidates or depth)

    allowed = set(slices) if slices else None
    usable = [
        gold
        for gold in golds
        if gold.answerable and gold.gold and (allowed is None or gold.slice in allowed)
    ]
    if not usable:
        raise ValueError("tidak ada query answerable untuk dievaluasi")

    keys = [f"{metric}@{k}" for metric in METRICS for k in cuts]
    result: dict = {
        "metric_version": METRIC_VERSION,
        "queries": len(golds),
        "usable": len(usable),
        "answerable": sum(1 for gold in golds if gold.answerable),
        "unanswerable": sum(1 for gold in golds if not gold.answerable),
        "skipped": sum(1 for gold in golds if gold.answerable and not gold.gold),
        "ks": cuts,
        "slices": sorted({gold.slice for gold in usable}),
        "candidate_depth": search_depth,
        "modes": {},
    }

    for mode in modes:
        rows: list[dict] = []
        for gold in tqdm(usable, desc=f"Retrieval {mode}", unit="query", disable=not progress, position=1, leave=False):
            hits = retriever.search(gold.query, mode=mode, top_k=search_depth)
            if rerank is not None:
                hits = list(rerank(gold.query, hits, depth))
            rows.append(
                {
                    "query_id": gold.query_id,
                    "slice": gold.slice,
                    "scores": score_query(hits, gold, cuts),
                    "top_doc_ids": [hit.doc_id for hit in hits],
                    "top_chunk_ids": [hit.chunk_id for hit in hits],
                    "top_hits": [
                        {
                            "chunk_id": hit.chunk_id,
                            "doc_id": hit.doc_id,
                            "char_start": hit.char_start,
                            "char_end": hit.char_end,
                            "score": hit.score,
                            "rank": hit.rank,
                            "source": hit.source,
                        }
                        for hit in hits
                    ],
                }
            )

        by_slice: dict[str, dict] = {}
        for slice_name in sorted({row["slice"] for row in rows}):
            subset = [row for row in rows if row["slice"] == slice_name]
            by_slice[slice_name] = {
                "queries": len(subset),
                "summary": _mean(subset, keys),
            }

        result["modes"][mode] = {
            "summary": _mean(rows, keys),
            "by_slice": by_slice,
            "per_query": rows,
        }
    return result


def evaluate_ranked(
    rankings: dict[str, Sequence[Hit]],
    golds: Sequence[GoldQuery],
    *,
    modes: Sequence[str],
    ks: Sequence[int],
    slices: Sequence[str] | None = None,
) -> dict:
    """Score already-observed rankings keyed by query id.

    A missing key means the query was not executed and is excluded from the
    metric denominator. An explicitly present empty list is an observed empty
    ranking and is scored normally.
    """
    cuts = sorted({int(k) for k in ks})
    if not cuts or cuts[0] < 1:
        raise ValueError("ks harus berisi angka >= 1")
    allowed = set(slices) if slices else None
    eligible = [
        gold for gold in golds
        if gold.answerable and gold.gold and (allowed is None or gold.slice in allowed)
    ]
    missing = [gold.query_id for gold in eligible if gold.query_id not in rankings]
    present = [gold for gold in eligible if gold.query_id in rankings]
    eligible_ids = {gold.query_id for gold in eligible}
    skipped_ids = sorted(
        gold.query_id for gold in golds if gold.answerable and not gold.gold
    )
    unused = sorted(set(rankings) - eligible_ids)
    keys = [f"{metric}@{k}" for metric in METRICS for k in cuts]
    result: dict = {
        "metric_version": METRIC_VERSION,
        "ranking_key": "query_id",
        "queries": len(golds),
        "eligible": len(eligible),
        "usable": len(present),
        "covered": len(present),
        "missing_queries": missing,
        "coverage": (len(present) / len(eligible)) if eligible else None,
        "answerable": sum(1 for gold in golds if gold.answerable),
        "unanswerable": sum(1 for gold in golds if not gold.answerable),
        "skipped": len(skipped_ids),
        "skipped_queries": skipped_ids,
        "unused_rankings": unused,
        "ks": cuts,
        "slices": sorted({gold.slice for gold in present}),
        "modes": {},
    }
    for mode in modes:
        rows = [
            {
                "query_id": gold.query_id,
                "slice": gold.slice,
                "scores": score_query(list(rankings[gold.query_id]), gold, cuts),
                "top_doc_ids": [hit.doc_id for hit in rankings[gold.query_id]],
                "top_chunk_ids": [hit.chunk_id for hit in rankings[gold.query_id]],
                "top_hits": [
                    {
                        "chunk_id": hit.chunk_id,
                        "doc_id": hit.doc_id,
                        "char_start": hit.char_start,
                        "char_end": hit.char_end,
                        "score": hit.score,
                        "rank": hit.rank,
                        "source": hit.source,
                    }
                    for hit in rankings[gold.query_id]
                ],
            }
            for gold in present
        ]
        by_slice = {}
        for slice_name in sorted({row["slice"] for row in rows}):
            subset = [row for row in rows if row["slice"] == slice_name]
            by_slice[slice_name] = {"queries": len(subset), "summary": _mean(subset, keys)}
        result["modes"][mode] = {
            "summary": _mean(rows, keys) if rows else {},
            "by_slice": by_slice,
            "per_query": rows,
        }
    return result


def _metric_columns(ks: Sequence[int]) -> list[str]:
    return [f"{metric}@{k}" for metric in METRICS for k in ks]


def render_markdown(result: dict, meta: dict | None = None) -> str:
    meta = meta or {}
    ks = result.get("ks", [])
    columns = _metric_columns(ks)
    lines = [
        "# Test retrieval",
        "",
        f"- queries: {result.get('queries', 0)}",
        f"- answerable: {result.get('answerable', 0)}",
        f"- unanswerable: {result.get('unanswerable', 0)}",
        f"- skipped answerable without gold: {result.get('skipped', 0)}",
        f"- metric version: `{result.get('metric_version', METRIC_VERSION)}`",
        f"- qrels: `{meta.get('qrels', '')}`",
        f"- strategy: `{meta.get('strategy', '')}`",
        f"- index_version: `{str(meta.get('index_version', ''))[:12]}`",
        f"- policy: `{meta.get('policy', '')}`",
        "",
        "Gold dinilai pada level span. `doc_ndcg` historis bersifat binary;",
        "`doc_ndcg_graded` memakai level dokumen tertinggi. `span_hit` hanya",
        "menuntut irisan minimal, sedangkan `span_overlap` dan `span_cover`",
        "mengukur cakupan karakter.",
        "",
        "| Mode | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for mode, payload in result.get("modes", {}).items():
        summary = payload["summary"]
        lines.append(
            f"| `{mode}` | " + " | ".join(f"{summary[column]:.3f}" for column in columns) + " |"
        )

    if ks:
        last = ks[-1]
        lines.extend(
            [
                "",
                f"## Per slice (doc_recall@{last} / span_cover@{last})",
                "",
                "| Slice | Mode | doc_recall | span_cover | Queries |",
                "|---|---|---|---|---|",
            ]
        )
        for slice_name in result.get("slices", []):
            for mode, payload in result.get("modes", {}).items():
                block = payload["by_slice"].get(slice_name)
                if not block:
                    continue
                summary = block["summary"]
                lines.append(
                    f"| `{slice_name}` | `{mode}` | "
                    f"{summary[f'doc_recall@{last}']:.3f} | "
                    f"{summary[f'span_cover@{last}']:.3f} | {block['queries']} |"
                )
    lines.append("")
    return "\n".join(lines)
