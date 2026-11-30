#!/usr/bin/env python3
"""Score B6 predictions against a tool-query set.

    python scripts/score_b6_tools.py \
      --expected data/benchmark/tools/dev_tools.jsonl \
      --predictions artifacts/runs/B6-r00/predictions.jsonl

Tool selection, argument accuracy and execution success are deterministic.
Answer correctness/citation support still need human judgments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pokerag.core.jsonl import read_jsonl


def score(expected_path: Path, predictions_path: Path) -> dict:
    expected = {str(row["query_id"]): row for row in read_jsonl(expected_path)}
    predictions = {str(row["query_id"]): row for row in read_jsonl(predictions_path)}

    rows: list[dict] = []
    for query_id, gold in expected.items():
        prediction = predictions.get(query_id, {})
        traces = prediction.get("tool_trace") or []
        expected_tool = gold.get("expected_tool")
        expected_args = gold.get("expected_args") or {}

        tool_hit = any(trace.get("tool") == expected_tool for trace in traces)
        args_hit = any(
            trace.get("tool") == expected_tool
            and all(
                trace.get("arguments", {}).get(key) == value
                for key, value in expected_args.items()
            )
            for trace in traces
        )
        execution = any(
            trace.get("tool") == expected_tool and trace.get("ok")
            for trace in traces
        )
        temporal = (prediction.get("temporal") or {}).get("status")
        rows.append(
            {
                "query_id": query_id,
                "expected_tool": expected_tool,
                "tools": [trace.get("tool") for trace in traces],
                "tool_hit": tool_hit,
                "args_hit": args_hit,
                "execution": execution,
                "temporal": temporal,
                "temporal_match": temporal == "match",
                "abstained": bool(prediction.get("abstained")),
                "text": prediction.get("text"),
            }
        )

    total = len(rows) or 1
    summary = {
        "queries": len(rows),
        "tool_selection_accuracy": sum(row["tool_hit"] for row in rows) / total,
        "argument_accuracy": sum(row["args_hit"] for row in rows) / total,
        "execution_success_rate": sum(row["execution"] for row in rows) / total,
        "temporal_match_rate": sum(row["temporal_match"] for row in rows) / total,
        "abstain_rate": sum(row["abstained"] for row in rows) / total,
    }
    return {"summary": summary, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="score-b6-tools")
    parser.add_argument("--expected", default="data/benchmark/tools/dev_tools.jsonl")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    result = score(Path(args.expected), Path(args.predictions))
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"json: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
