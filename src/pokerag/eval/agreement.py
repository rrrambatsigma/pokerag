"""Inter-annotator agreement from aligned original judgments.

Only rows that carry two original annotator levels are used. Adjudicator rows,
query summaries, and curator addendum rows are excluded from the pair set. The
report never changes a label.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import read_json, read_jsonl, write_json

LABELS = (0, 1, 2)


def _weight(left: int, right: int, scheme: str) -> float:
    if scheme == "identity":
        return 1.0 if left == right else 0.0
    distance = abs(int(left) - int(right))
    if scheme == "linear":
        return 1.0 - distance / (len(LABELS) - 1)
    if scheme == "quadratic":
        return 1.0 - (distance**2) / ((len(LABELS) - 1) ** 2)
    raise ValueError(f"weighting tidak dikenal: {scheme}")


def _kappa(matrix: list[list[int]], weighting: str = "identity") -> float | None:
    total = sum(sum(row) for row in matrix)
    if total == 0:
        return None
    observed = 0.0
    expected = 0.0
    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[row][col] for row in range(len(LABELS))) for col in range(len(LABELS))]
    for left in range(len(LABELS)):
        for right in range(len(LABELS)):
            weight = _weight(left, right, weighting)
            observed += weight * matrix[left][right] / total
            expected += weight * row_totals[left] * col_totals[right] / (total * total)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def agreement(
    path: str | Path,
    *,
    dataset: str,
    weighting: str = "quadratic",
    pair: Sequence[str] | None = None,
) -> dict:
    path = Path(path)
    rows = list(read_jsonl(path))
    usable = [row for row in rows if isinstance(row.get("annotator_levels"), Mapping)]
    pair_names = list(pair) if pair else sorted(
        {str(name) for row in usable for name in row["annotator_levels"]}
    )
    if len(pair_names) != 2:
        raise ValueError(
            f"{path}: agreement membutuhkan tepat dua annotator, ditemukan {pair_names}"
        )
    left_name, right_name = pair_names
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    pair_counts: Counter[tuple[int, int]] = Counter()
    by_query: dict[str, list[dict]] = defaultdict(list)
    left_dist: Counter[int] = Counter()
    right_dist: Counter[int] = Counter()
    ignored = 0
    used = 0
    for row in usable:
        levels = row["annotator_levels"]
        if left_name not in levels or right_name not in levels:
            ignored += 1
            continue
        left = levels[left_name]
        right = levels[right_name]
        if left not in LABELS or right not in LABELS:
            raise ValueError(f"{path}: nilai label tidak valid pada {row.get('query_id')}")
        left, right = int(left), int(right)
        matrix[left][right] += 1
        pair_counts[(min(left, right), max(left, right))] += 1
        left_dist[left] += 1
        right_dist[right] += 1
        used += 1
        if left != right:
            by_query[str(row.get("query_id"))].append(
                {
                    "query_id": row.get("query_id"),
                    "chunk_id": row.get("chunk_id"),
                    "doc_id": row.get("doc_id"),
                    left_name: left,
                    right_name: right,
                    "adjudicated_level": row.get("relevance_level"),
                }
            )
    diagonal = sum(matrix[index][index] for index in range(len(LABELS)))
    return {
        "format": "pokerag-agreement-v1",
        "dataset": dataset,
        "source": {"path": str(path), "sha256": sha256_file(path)},
        "pair": [left_name, right_name],
        "weighting": weighting,
        "rows_total": len(rows),
        "rows_with_levels": len(usable),
        "rows_used": used,
        "rows_ignored": ignored,
        "raw_agreement": (diagonal / used) if used else None,
        "cohen_kappa_unweighted": _kappa(matrix, "identity"),
        f"cohen_kappa_weighted_{weighting}": _kappa(matrix, weighting),
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows": left_name,
            "columns": right_name,
            "matrix": matrix,
        },
        "label_distribution": {
            left_name: {label: left_dist.get(label, 0) for label in LABELS},
            right_name: {label: right_dist.get(label, 0) for label in LABELS},
        },
        "disagreement_pairs": {
            f"{left}-{right}": count
            for (left, right), count in sorted(pair_counts.items())
            if left != right
        },
        "disagreements_by_query": dict(sorted(by_query.items())),
        "disagreement_rows": sum(len(items) for items in by_query.values()),
        "adjudication": provenance(path, rows),
    }


def load_agreement_inputs(
    core: str | Path,
    complex_path: str | Path,
) -> dict:
    return {
        "core": agreement(core, dataset="core"),
        "complex": agreement(complex_path, dataset="complex"),
    }


def provenance(path: str | Path, raw_rows: Sequence[Mapping[str, Any]] | None = None) -> dict:
    rows = list(raw_rows) if raw_rows is not None else list(read_jsonl(Path(path)))
    adjudicators = Counter(str(row.get("annotator") or "") for row in rows if row.get("annotator"))
    return {
        "path": str(path),
        "sha256": sha256_file(Path(path)),
        "rows": len(rows),
        "adjudicators": dict(adjudicators),
        "resolution_notes": sum(1 for row in rows if row.get("resolution_note")),
        "curator_rows": sum(1 for row in rows if row.get("role") == "addendum" or row.get("annotator") == "curator"),
        "annotator_level_rows": sum(1 for row in rows if row.get("annotator_levels")),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Inter-annotator agreement",
        "",
        f"- dataset: `{report['dataset']}`",
        f"- pair: `{report['pair'][0]}` vs `{report['pair'][1]}`",
        f"- rows used: {report['rows_used']} of {report['rows_total']}",
        f"- raw agreement: {report['raw_agreement']:.4f}",
        f"- Cohen's kappa unweighted: {report['cohen_kappa_unweighted']:.4f}",
        f"- Cohen's kappa weighted ({report['weighting']}): {report[f'cohen_kappa_weighted_{report["weighting"]}']:.4f}",
        "",
        "Weighting: quadratic, `w(i,j) = 1 - (i-j)^2 / (K-1)^2`.",
        "Rows without both original annotator levels, summaries, and adjudicator-only rows are excluded.",
        "",
        "## Confusion matrix",
        "",
        f"| {report['confusion_matrix']['rows']} \\ {report['confusion_matrix']['columns']} | 0 | 1 | 2 |",
        "|---|---:|---:|---:|",
    ]
    for label, row in zip(LABELS, report["confusion_matrix"]["matrix"]):
        lines.append(f"| {label} | " + " | ".join(str(value) for value in row) + " |")
    lines += [
        "",
        "## Label distribution",
        "",
        "| Label | " + " | ".join(report["pair"]) + " |",
        "|---|---:|---:|",
    ]
    for label in LABELS:
        lines.append(
            f"| {label} | {report['label_distribution'][report['pair'][0]].get(str(label), report['label_distribution'][report['pair'][0]].get(label, 0))} | "
            f"{report['label_distribution'][report['pair'][1]].get(str(label), report['label_distribution'][report['pair'][1]].get(label, 0))} |"
        )
    lines += [
        "",
        "## Disagreement summary",
        "",
        "| Label pair | Rows |",
        "|---|---:|",
    ]
    for pair, count in report["disagreement_pairs"].items():
        lines.append(f"| {pair} | {count} |")
    lines += [
        "",
        f"Disagreement rows: {report['disagreement_rows']} across {len(report['disagreements_by_query'])} queries.",
        "No labels were changed to improve agreement.",
        "",
        "## Adjudication provenance",
        "",
        f"- rows: {report.get('adjudication', {}).get('rows')}",
        f"- adjudicators: {report.get('adjudication', {}).get('adjudicators')}",
        f"- resolution notes: {report.get('adjudication', {}).get('resolution_notes')}",
        f"- curator rows: {report.get('adjudication', {}).get('curator_rows')}",
        "",
    ]
    return "\n".join(lines)


def write_report(result: Mapping[str, Any], output: str | Path, docs: str | Path | None = None) -> None:
    write_json(Path(output), result)
    if docs is not None:
        from pokerag.core.jsonl import atomic_write_text
        atomic_write_text(Path(docs), render_markdown(result))
