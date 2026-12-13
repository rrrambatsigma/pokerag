#!/usr/bin/env python3
"""Summarise ladder runs from their manifests into one CSV.

Every ``pokerag-generate`` run writes ``manifest.json`` and
``predictions.jsonl``. Comparing 21 runs by hand is error-prone, so this script
reads the manifests, extracts the fields a report needs, and writes one row per
run.

Usage:
    python scripts/collect_runs.py
    python scripts/collect_runs.py --runs artifacts/runs --out artifacts/reports/runs-summary.csv
    python scripts/collect_runs.py --runs artifacts/runs artifacts/runs/A3-noverifier
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

FIELDS = (
    "condition",
    "run_set",
    "run_index",
    "seed",
    "mode",
    "strategy",
    "verifier",
    "planner",
    "rerank",
    "adapter_sha256",
    "index_version",
    "code_dirty",
    "requests",
    "predictions",
    "abstain_rate",
    "errors",
    "repairs",
    "latency_p50_ms",
    "latency_p95_ms",
    "input_tokens",
    "output_tokens",
    "prompt_version",
    "created_at",
    "run_dir",
)


def load_row(run_dir: Path, condition: str) -> dict | None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        print(f"lewati {run_dir}: manifest bukan JSON ({error})", file=sys.stderr)
        return None

    extra = manifest.get("extra") or {}
    summary = manifest.get("summary") or {}
    latency = summary.get("latency_ms") or {}
    tokens = summary.get("tokens") or {}
    predictions = run_dir / "predictions.jsonl"
    lines = 0
    if predictions.is_file():
        with predictions.open(encoding="utf-8") as handle:
            lines = sum(1 for line in handle if line.strip())

    return {
        "condition": condition,
        "run_set": manifest.get("run_set", ""),
        "run_index": manifest.get("run_index", ""),
        "seed": (manifest.get("sampling") or {}).get("seed", ""),
        "mode": manifest.get("mode", ""),
        "strategy": manifest.get("strategy", ""),
        "verifier": extra.get("verifier", ""),
        "planner": extra.get("planner", ""),
        "rerank": extra.get("rerank", ""),
        "adapter_sha256": (extra.get("adapter_sha256") or "")[:12],
        "index_version": str(manifest.get("index_version", ""))[:12],
        "code_dirty": manifest.get("code_dirty", ""),
        "requests": summary.get("requests", ""),
        "predictions": lines,
        "abstain_rate": summary.get("abstain_rate", ""),
        "errors": summary.get("errors", ""),
        "repairs": summary.get("repairs", ""),
        "latency_p50_ms": round(latency.get("p50", 0.0)) if latency else "",
        "latency_p95_ms": round(latency.get("p95", 0.0)) if latency else "",
        "input_tokens": tokens.get("input_total", ""),
        "output_tokens": tokens.get("output_total", ""),
        "prompt_version": extra.get("prompt_set_version", ""),
        "created_at": manifest.get("created_at", ""),
        "run_dir": str(run_dir),
    }


def scan(roots: list[Path], labels: list[str] | None) -> list[dict]:
    rows: list[dict] = []
    for index, root in enumerate(roots):
        if not root.is_dir():
            print(f"lewati {root}: folder tidak ada", file=sys.stderr)
            continue
        if labels and index < len(labels) and labels[index]:
            condition = labels[index]
        else:
            condition = root.name
        candidates = [path for path in root.iterdir() if path.is_dir()]
        if (root / "manifest.json").is_file():
            candidates.append(root)
        for run_dir in sorted(candidates):
            row = load_row(run_dir, condition)
            if row is not None:
                rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=[Path("artifacts/runs")],
        help="satu atau lebih folder berisi run-*",
    )
    parser.add_argument(
        "--label",
        nargs="+",
        default=None,
        help="label kondisi per --runs, mis. runs A3-noverifier",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/reports/runs-summary.csv"),
    )
    args = parser.parse_args(argv)

    rows = scan(args.runs, args.label)
    if not rows:
        print("tidak ada run ditemukan", file=sys.stderr)
        return 1

    rows.sort(key=lambda row: (str(row["condition"]), str(row["run_set"]), str(row["run_index"])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    header = f"{'condition':<16} {'set':<4} {'r':<2} {'seed':<5} {'pred':<5} {'p50 s':<8} {'abstain':<8} {'repairs':<8} {'dirty':<6}"
    print(header)
    print("-" * len(header))
    for row in rows:
        p50 = row["latency_p50_ms"]
        p50_s = f"{p50 / 1000:.1f}" if isinstance(p50, (int, float)) else "-"
        print(
            f"{str(row['condition']):<16} {str(row['run_set']):<4} {str(row['run_index']):<2} "
            f"{str(row['seed']):<5} {str(row['predictions']):<5} {p50_s:<8} "
            f"{str(row['abstain_rate']):<8} {str(row['repairs']):<8} {str(row['code_dirty']):<6}"
        )

    print(f"\n{len(rows)} run -> {args.out}")
    dirty = [row for row in rows if row["code_dirty"] is True]
    if dirty:
        print(
            f"peringatan: {len(dirty)} run dibuat dari working tree kotor "
            "(code_dirty=true); commit dulu untuk laporan final",
            file=sys.stderr,
        )
    short = [row for row in rows if str(row["predictions"]) not in ("", "100")]
    if short:
        print(
            f"peringatan: {len(short)} run tidak punya tepat 100 prediksi",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
