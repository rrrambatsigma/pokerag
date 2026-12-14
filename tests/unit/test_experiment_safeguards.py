from __future__ import annotations

import json
from pathlib import Path

from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.experiments.cli import main as cli_main
from pokerag.experiments.identity import build_execution_identity, find_execution, run_dir, validate_completed_run
from pokerag.experiments.spec import ConditionSpec, DatasetSpec, ExperimentSpec, expand
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold


def make_spec(tmp_path: Path, *, id: str = "safe") -> ExperimentSpec:
    queries = tmp_path / "queries.jsonl"
    qrels = tmp_path / "qrels.jsonl"
    write_jsonl(queries, [{"query_id": "q1", "text": "one"}])
    write_gold(qrels, [GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d1", (GoldSpan(0, 10),)),), ("A",))])
    return ExperimentSpec(
        id=id,
        title=id,
        kind="retrieval",
        stage="dev",
        dataset=DatasetSpec(name="dev", dataset="dev", split="dev", queries=str(queries), qrels=str(qrels)),
        conditions=[ConditionSpec(id="dense", variant="B3", overrides={"mode": "dense", "retrieval_config": "configs/retrieval.qdrant.yaml"})],
        seeds=[7],
    )


def test_cli_dry_run_creates_no_experiment_artifacts(tmp_path: Path, capsys) -> None:
    spec = make_spec(tmp_path)
    spec_path = tmp_path / "spec.yaml"
    import yaml
    spec_path.write_text(yaml.safe_dump(spec.model_dump(), sort_keys=False), encoding="utf-8")
    code = cli_main(["--root", str(tmp_path), "run", str(spec_path), "--dry-run"])
    assert code == 0
    assert not (tmp_path / "artifacts/experiments").exists()
    assert "pokerag-experiment-preflight-v1" in capsys.readouterr().out


def _fake_generation_run(path: Path, identity: dict, query_ids: list[str]) -> None:
    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"qrels_sha256": identity["dataset"]["qrels"]["sha256"], "extra": {"effective": identity["effective_config"]}})
    write_jsonl(path / "predictions.jsonl", [{"query_id": query_id, "text": "x"} for query_id in query_ids])
    write_jsonl(path / "requests.jsonl", [{"query_id": query_id} for query_id in query_ids])
    write_json(path / "run.json", {
        "status": "complete",
        "kind": "generation",
        "execution_sha256": identity["execution_sha256"],
        "execution_identity": identity,
    })


def test_completed_generation_validation_rejects_missing_prediction(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    spec.kind = "generation"
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    _fake_generation_run(path, identity, ["q1"])
    assert validate_completed_run(path) == []
    write_jsonl(path / "predictions.jsonl", [])
    assert any("jumlah predictions" in problem for problem in validate_completed_run(path))


def test_corrupt_run_is_not_reused(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    path.mkdir(parents=True)
    write_json(path / "run.json", {"status": "running", "execution_sha256": identity["execution_sha256"]})
    write_json(path / "manifest.json", {})
    assert find_execution(tmp_path, identity["execution_sha256"]) is None
    assert path.is_dir()
