"""Evaluate completed experiment runs without rerunning retrieval or generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, write_json
from pokerag.eval.cli import load_judgments, load_predictions
from pokerag.eval.generation import evaluate_generation
from pokerag.eval.qrels import load_gold
from pokerag.eval.tools import load_expected, load_predictions as load_tool_predictions, score_tools


def _run_payload(path: Path) -> dict:
    if not (path / "run.json").is_file():
        raise FileNotFoundError(f"run.json tidak ada di {path}")
    return read_json(path / "run.json")


def evaluate_run(
    path: str | Path,
    *,
    judgments_path: str | Path | None = None,
    qrels_path: str | Path | None = None,
) -> dict:
    path = Path(path)
    payload = _run_payload(path)
    identity = payload.get("execution_identity") or {}
    kind = payload.get("kind")
    if kind == "retrieval":
        result = read_json(path / "retrieval.json")
        return {
            "execution_sha256": payload.get("execution_sha256"),
            "kind": "retrieval",
            "identity": identity,
            "result": result,
            "evaluation_sha256": sha256_json(result),
        }
    if identity.get("experiment_kind") == "tool":
        expected_path = identity.get("dataset", {}).get("queries", {}).get("path")
        if not expected_path:
            raise ValueError(f"{path}: identity tanpa expected tool queries")
        result = score_tools(
            load_expected(Path(expected_path)),
            load_tool_predictions(path / "predictions.jsonl"),
        )
        return {
            "execution_sha256": payload.get("execution_sha256"),
            "kind": "tool",
            "identity": identity,
            "result": result,
            "evaluation_sha256": sha256_json(result),
        }
    dataset = identity.get("dataset") or {}
    selected_qrels = qrels_path or dataset.get("qrels", {}).get("path")
    if not selected_qrels:
        raise ValueError(f"{path}: identity tanpa qrels")
    golds = load_gold(Path(selected_qrels))
    predictions = load_predictions(path / "predictions.jsonl")
    judgments = load_judgments(Path(judgments_path)) if judgments_path else []
    result = evaluate_generation(golds, predictions, judgments)
    result["meta"] = {
        "qrels": str(selected_qrels),
        "qrels_sha256": sha256_file(Path(selected_qrels)),
        "predictions": str(path / "predictions.jsonl"),
        "judgments": str(judgments_path) if judgments_path else None,
        "judgment_version": sha256_file(Path(judgments_path)) if judgments_path else None,
        "execution_sha256": payload.get("execution_sha256"),
    }
    return {
        "execution_sha256": payload.get("execution_sha256"),
        "kind": "generation",
        "identity": identity,
        "result": result,
        "evaluation_sha256": sha256_json(result),
    }


def evaluate_experiment(
    experiment_dir: str | Path,
    *,
    judgments_path: str | Path | None = None,
    qrels_path: str | Path | None = None,
) -> dict:
    experiment_dir = Path(experiment_dir)
    refs_path = experiment_dir / "refs.jsonl"
    if not refs_path.is_file():
        raise FileNotFoundError(f"refs.jsonl tidak ada: {refs_path}")
    from pokerag.core.jsonl import read_jsonl

    refs = list(read_jsonl(refs_path))
    metrics_dir = experiment_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    seen: set[str] = set()
    for ref in refs:
        if ref.get("outcome") not in ("executed", "reused"):
            continue
        path = ref.get("path")
        if not path:
            continue
        execution_sha = str(ref.get("execution_sha256") or "")
        if not execution_sha or execution_sha in seen:
            continue
        seen.add(execution_sha)
        result = evaluate_run(path, judgments_path=judgments_path, qrels_path=qrels_path)
        evaluation_sha = result["evaluation_sha256"]
        evaluation_path = metrics_dir / f"{execution_sha}-{evaluation_sha[:12]}.json"
        write_json(evaluation_path, result)
        entries.append(
            {
                "condition_id": ref.get("condition_id"),
                "seed": ref.get("seed"),
                "execution_sha256": execution_sha,
                "evaluation_sha256": evaluation_sha,
                "evaluation_path": str(evaluation_path),
                "run_path": path,
                "kind": result["kind"],
            }
        )
    summary = {
        "format": "pokerag-experiment-evaluation-v1",
        "experiment_id": experiment_dir.name,
        "runs": entries,
        "count": len(entries),
    }
    write_json(experiment_dir / "evaluation.json", summary)
    return summary
