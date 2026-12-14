"""Deterministic tool-use metrics for B6-style predictions.

These metrics read actual tool traces, not prose claims. Argument correctness is
an exact match on the expected argument object by default; a subset check is
reported separately so extra arguments are visible instead of silently ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from pokerag.core.jsonl import read_jsonl

DEFAULT_MAX_CALLS = 2
DEFAULT_TIMEOUT_MS = 2000.0


def load_expected(path: str | Path) -> dict[str, dict]:
    rows = {str(row["query_id"]): row for row in read_jsonl(Path(path))}
    if not rows:
        raise ValueError(f"{path}: expected tool query kosong")
    return rows


def load_predictions(path: str | Path) -> dict[str, dict]:
    rows = {str(row["query_id"]): row for row in read_jsonl(Path(path))}
    if not rows:
        raise ValueError(f"{path}: predictions kosong")
    return rows


def _calls(prediction: Mapping[str, Any]) -> list[dict]:
    return [dict(item) for item in (prediction.get("tool_trace") or [])]


def score_tools(
    expected: Mapping[str, Mapping[str, Any]],
    predictions: Mapping[str, Mapping[str, Any]],
    *,
    max_calls: int = DEFAULT_MAX_CALLS,
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
) -> dict:
    rows: list[dict] = []
    for query_id, gold in sorted(expected.items()):
        prediction = predictions.get(query_id, {})
        calls = _calls(prediction)
        expected_tool = str(gold.get("expected_tool") or "")
        expected_args = dict(gold.get("expected_args") or {})
        matching = [call for call in calls if call.get("tool") == expected_tool]
        args_exact = bool(
            matching
            and any(call.get("arguments") == expected_args for call in matching)
        )
        args_subset = bool(
            matching
            and any(
                all(call.get("arguments", {}).get(key) == value for key, value in expected_args.items())
                for call in matching
            )
        )
        execution = bool(matching and any(bool(call.get("ok")) for call in matching))
        unauthorized = [call for call in calls if call.get("authorized") is False]
        unexpected = [call for call in calls if call.get("tool") != expected_tool]
        unsafe = unauthorized + [call for call in unexpected if call not in unauthorized]
        slow = [
            call
            for call in calls
            if call.get("elapsed_ms") is not None and float(call["elapsed_ms"]) > timeout_ms
        ]
        temporal = (prediction.get("temporal") or {}).get("status")
        rows.append(
            {
                "query_id": query_id,
                "expected_tool": expected_tool,
                "tools": [call.get("tool") for call in calls],
                "call_count": len(calls),
                "tool_hit": bool(matching),
                "args_exact": args_exact,
                "args_subset": args_subset,
                "execution": execution,
                "unauthorized_calls": len(unauthorized),
                "unexpected_calls": len(unexpected),
                "unsafe_calls": len(unsafe),
                "budget_violation": len(calls) > max_calls,
                "timeout_violations": len(slow),
                "temporal": temporal,
                "temporal_match": temporal == "match",
                "abstained": bool(prediction.get("abstained")),
                "text": prediction.get("text"),
            }
        )
    total = len(rows)
    return {
        "format": "pokerag-tool-metrics-v1",
        "queries": total,
        "policy": {"max_calls": max_calls, "timeout_ms": timeout_ms},
        "summary": {
            "tool_selection_accuracy": sum(row["tool_hit"] for row in rows) / total,
            "argument_accuracy_exact": sum(row["args_exact"] for row in rows) / total,
            "argument_accuracy_subset": sum(row["args_subset"] for row in rows) / total,
            "execution_success_rate": sum(row["execution"] for row in rows) / total,
            "unsafe_call_rate": sum(row["unsafe_calls"] for row in rows) / total,
            "authorization_denial_rate": sum(row["unauthorized_calls"] for row in rows) / total,
            "budget_violation_rate": sum(row["budget_violation"] for row in rows) / total,
            "timeout_violation_rate": sum(row["timeout_violations"] > 0 for row in rows) / total,
            "temporal_match_rate": sum(row["temporal_match"] for row in rows) / total,
            "abstain_rate": sum(row["abstained"] for row in rows) / total,
        },
        "rows": rows,
    }


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# Tool evaluation",
        "",
        f"- queries: {result['queries']}",
        f"- max calls: {result['policy']['max_calls']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in result["summary"].items():
        lines.append(f"| `{key}` | {value:.4f} |")
    lines += [
        "",
        "Unsafe call means an unauthorized call or a call to a tool outside the expected tool set.",
        "Argument exact requires exactly the expected argument object; subset is reported separately.",
        "",
        "## Per query",
        "",
        "| Query | Tool hit | Args exact | Execution | Unsafe | Budget | Temporal |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| `{row['query_id']}` | {int(row['tool_hit'])} | {int(row['args_exact'])} | "
            f"{int(row['execution'])} | {row['unsafe_calls']} | {int(row['budget_violation'])} | "
            f"{row['temporal'] or 'not_recorded'} |"
        )
    lines.append("")
    return "\n".join(lines)
