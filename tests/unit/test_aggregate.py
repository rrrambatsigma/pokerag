from __future__ import annotations

from pathlib import Path

from pokerag.core.jsonl import write_json
from pokerag.experiments.aggregate import aggregate


def metric_file(path: Path, value: float) -> None:
    write_json(path, {
        "kind": "generation",
        "result": {
            "metrics": {"correct": value},
            "answer_coverage": value,
            "cost": {"manifest_summary": {"latency_ms": {"p50": 10, "p95": 20}, "tokens": {"input_total": 5, "output_total": 2}, "repairs": 0, "abstain_rate": 0}},
            "per_query": [],
            "by_slice": {},
        },
    })


def test_aggregate_retains_blocked_incomplete_and_failed(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    one = metrics / "one.json"
    two = metrics / "two.json"
    metric_file(one, 1.0)
    metric_file(two, 0.0)
    write_json(tmp_path / "result.json", {
        "refs": [
            {"condition_id": "failed", "outcome": "failed", "status": "active"},
            {"condition_id": "blocked", "outcome": "skipped", "status": "blocked"},
            {"condition_id": "incomplete", "outcome": "executed", "status": "active"},
            {"condition_id": "incomplete", "outcome": "skipped", "status": "active"},
            {"condition_id": "incomplete", "outcome": "skipped", "status": "active"},
            {"condition_id": "complete", "outcome": "reused", "status": "active"},
        ]
    })
    write_json(tmp_path / "evaluation.json", {
        "experiment_id": "x",
        "runs": [
            {"condition_id": "failed", "seed": 7, "execution_sha256": "f", "evaluation_path": str(one), "kind": "generation"},
            {"condition_id": "incomplete", "seed": 7, "execution_sha256": "i", "evaluation_path": str(two), "kind": "generation"},
            {"condition_id": "complete", "seed": 7, "execution_sha256": "c", "evaluation_path": str(one), "kind": "generation"},
        ],
    })
    result = aggregate(tmp_path)
    assert result["conditions"]["failed"]["status"] == "failed"
    assert result["conditions"]["blocked"]["status"] == "blocked"
    assert result["conditions"]["incomplete"]["status"] == "incomplete"
    assert result["conditions"]["complete"]["status"] == "complete"
    assert result["conditions"]["incomplete"]["expected_runs"] == 3
    assert result["conditions"]["incomplete"]["evaluated_runs"] == 1
    assert result["conditions"]["failed"]["metrics"]
