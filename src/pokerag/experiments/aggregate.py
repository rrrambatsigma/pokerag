"""Aggregate per-query and per-seed experiment metrics."""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import read_json, write_json


def _numbers(payload: Mapping[str, Any]) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for key, value in payload.items():
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            values[key] = float(value)
    return values


def flat_metrics(result: Mapping[str, Any]) -> dict[str, float | None]:
    kind = result.get("kind")
    payload = result.get("result") or {}
    flat: dict[str, float | None] = {}
    if kind == "retrieval":
        for mode, block in (payload.get("modes") or {}).items():
            for key, value in (block.get("summary") or {}).items():
                flat[f"{mode}/{key}"] = float(value) if isinstance(value, (int, float)) else None
            for slice_name, slice_block in (block.get("by_slice") or {}).items():
                for key, value in (slice_block.get("summary") or {}).items():
                    flat[f"{mode}/{slice_name}/{key}"] = float(value) if isinstance(value, (int, float)) else None
    elif kind == "tool":
        for key, value in _numbers(payload.get("summary") or {}).items():
            flat[f"tool/{key}"] = value
    else:
        for key, value in _numbers(payload.get("metrics") or {}).items():
            flat[key] = value
        flat["answer_coverage"] = payload.get("answer_coverage")
        cost = payload.get("cost") or {}
        summary = cost.get("manifest_summary") or {}
        latency = summary.get("latency_ms") or {}
        tokens = summary.get("tokens") or {}
        if latency.get("p50") is not None:
            flat["cost/latency_p50_ms"] = float(latency["p50"])
        if latency.get("p95") is not None:
            flat["cost/latency_p95_ms"] = float(latency["p95"])
        if tokens.get("input_total") is not None:
            flat["cost/input_tokens"] = float(tokens["input_total"])
        if tokens.get("output_total") is not None:
            flat["cost/output_tokens"] = float(tokens["output_total"])
        if summary.get("repairs") is not None:
            flat["cost/repairs"] = float(summary["repairs"])
        if summary.get("abstain_rate") is not None:
            flat["cost/abstain_rate"] = float(summary["abstain_rate"])
        timing = cost.get("timing") or {}
        for key in ("warmup_ms", "model_load_ms", "inter_pass_ms", "retrieval_pass_ms", "generation_pass_ms"):
            if timing.get(key) is not None:
                flat[f"cost/{key}"] = float(timing[key])
        for slice_name, block in (payload.get("by_slice") or {}).items():
            for key, value in _numbers(block.get("metrics") or {}).items():
                flat[f"{slice_name}/{key}"] = value
            flat[f"{slice_name}/answer_coverage"] = block.get("answer_coverage")
    return flat


def _summary(values: list[float | None]) -> dict[str, Any]:
    present = [value for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "std": None, "values": values}
    return {
        "n": len(present),
        "mean": sum(present) / len(present),
        "std": statistics.stdev(present) if len(present) > 1 else None,
        "values": values,
    }


def aggregate(experiment_dir: str | Path) -> dict:
    experiment_dir = Path(experiment_dir)
    evaluation = read_json(experiment_dir / "evaluation.json")
    result = read_json(experiment_dir / "result.json") if (experiment_dir / "result.json").is_file() else {}
    refs = list(result.get("refs") or [])
    outcome_by_condition: dict[str, dict] = defaultdict(lambda: {"expected": 0, "executed": 0, "reused": 0, "skipped": 0, "failed": 0, "condition_status": "unknown"})
    for ref in refs:
        condition = str(ref.get("condition_id"))
        block = outcome_by_condition[condition]
        block["expected"] += 1
        block["condition_status"] = ref.get("status") or block["condition_status"]
        outcome = ref.get("outcome")
        if outcome in block:
            block[outcome] += 1
    rows_by_condition: dict[str, list[dict]] = defaultdict(list)
    for entry in evaluation.get("runs", []):
        path = Path(entry["evaluation_path"])
        result = read_json(path)
        rows_by_condition[str(entry["condition_id"])].append(
            {
                "seed": entry.get("seed"),
                "execution_sha256": entry.get("execution_sha256"),
                "metrics": flat_metrics(result),
            }
        )
    conditions: dict[str, dict] = {}
    all_metric_names: set[str] = set()
    for condition in sorted(set(rows_by_condition) | set(outcome_by_condition)):
        rows = rows_by_condition.get(condition, [])
        names = sorted({name for row in rows for name in row["metrics"]})
        all_metric_names.update(names)
        outcome = outcome_by_condition.get(condition, {})
        evaluated = len(rows)
        expected = int(outcome.get("expected", evaluated))
        failed = int(outcome.get("failed", 0))
        skipped = int(outcome.get("skipped", 0))
        if failed:
            status = "failed"
        elif evaluated == 0 and skipped == expected and expected > 0:
            status = "blocked"
        elif evaluated < expected:
            status = "incomplete"
        else:
            status = "complete"
        conditions[condition] = {
            "status": status,
            "condition_status": outcome.get("condition_status", "unknown"),
            "expected_runs": expected,
            "evaluated_runs": evaluated,
            "failed_runs": failed,
            "skipped_runs": skipped,
            "seeds": sorted({row["seed"] for row in rows if row["seed"] is not None}),
            "runs": len(rows),
            "metrics": {
                name: _summary([row["metrics"].get(name) for row in sorted(rows, key=lambda item: item["seed"] if item["seed"] is not None else -1)])
                for name in names
            },
        }
    payload = {
        "format": "pokerag-experiment-aggregate-v1",
        "experiment_id": evaluation.get("experiment_id"),
        "conditions": conditions,
        "metric_names": sorted(all_metric_names),
        "outcome": {
            "expected_runs": len(refs),
            "executed": sum(1 for ref in refs if ref.get("outcome") == "executed"),
            "reused": sum(1 for ref in refs if ref.get("outcome") == "reused"),
            "skipped": sum(1 for ref in refs if ref.get("outcome") == "skipped"),
            "failed": sum(1 for ref in refs if ref.get("outcome") == "failed"),
        },
    }
    for name in ("aggregate.json", "report.md"):
        previous = experiment_dir / name
        if previous.is_file():
            import shutil
            history = experiment_dir / "history"
            history.mkdir(parents=True, exist_ok=True)
            target = history / f"{previous.stem}-{sha256_file(previous)[:12]}{previous.suffix}"
            if not target.exists():
                shutil.copy2(previous, target)
    write_json(experiment_dir / "aggregate.json", payload)
    (experiment_dir / "report.md").write_text(render_markdown(payload), encoding="utf-8")
    return payload


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        f"# {payload.get('experiment_id')}",
        "",
        "Mean and sample standard deviation across seeds. `n` is the number of non-missing seeds.",
        "No best-seed selection is applied.",
        "",
    ]
    for condition, block in payload.get("conditions", {}).items():
        lines += [
            f"## {condition}",
            "",
            f"- status: {block.get('status')}",
            f"- expected runs: {block.get('expected_runs')}",
            f"- evaluated runs: {block.get('evaluated_runs')}",
            f"- failed / skipped: {block.get('failed_runs')} / {block.get('skipped_runs')}",
            f"- runs: {block['runs']}",
            f"- seeds: {', '.join(str(seed) for seed in block['seeds']) or 'retrieval (deterministic)'}",
            "",
            "| Metric | Mean | SD | n | Values |",
            "|---|---:|---:|---:|---|",
        ]
        for name, summary in block["metrics"].items():
            mean = "n/a" if summary["mean"] is None else f"{summary['mean']:.4f}"
            std = "n/a" if summary["std"] is None else f"{summary['std']:.4f}"
            values = ", ".join("n/a" if value is None else f"{value:.4f}" for value in summary["values"])
            lines.append(f"| `{name}` | {mean} | {std} | {summary['n']} | {values} |")
        lines.append("")
    return "\n".join(lines)
