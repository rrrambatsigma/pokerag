from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.experiments.cli import main as cli_main
from pokerag.experiments.identity import build_execution_identity, find_execution, run_dir, validate_completed_run
from pokerag.experiments.spec import ConditionSpec, DatasetSpec, ExperimentSpec, expand
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold

ROOT = Path(__file__).resolve().parents[2]


def prepare_root(root: Path) -> None:
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    for name in ("configs", "artifacts/indexes", "artifacts/adapters"):
        target = root / name
        source = ROOT / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)


def make_spec(tmp_path: Path, *, id: str = "safe") -> ExperimentSpec:
    prepare_root(tmp_path)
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
    from pokerag.core.hashing import sha256_file

    path.mkdir(parents=True)
    corpus = identity["effective_config"].get("corpus") or {}
    write_json(path / "manifest.json", {"qrels_sha256": identity["dataset"]["qrels"]["sha256"], "extra": {"effective": identity["effective_config"]}})
    write_jsonl(path / "predictions.jsonl", [{"query_id": query_id, "text": "x"} for query_id in query_ids])
    write_jsonl(path / "requests.jsonl", [{"query_id": query_id} for query_id in query_ids])
    write_jsonl(path / "evidence.jsonl", [
        {
            "query_id": query_id,
            "retrieval_status": "retrieved",
            "snapshot": corpus.get("snapshot"),
            "index_version": corpus.get("index_version"),
            "final_evidence": [],
        }
        for query_id in query_ids
    ])
    artifacts = {
        "manifest": "manifest.json",
        "predictions": "predictions.jsonl",
        "requests": "requests.jsonl",
        "evidence": "evidence.jsonl",
    }
    write_json(path / "run.json", {
        "status": "complete",
        "kind": "generation",
        "execution_sha256": identity["execution_sha256"],
        "execution_identity": identity,
        "artifacts": artifacts,
        "hashes": {key: sha256_file(path / filename) for key, filename in artifacts.items()},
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
    problems = validate_completed_run(path)
    assert problems
    assert any("predictions" in problem or "hash" in problem for problem in problems)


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


def test_retrieval_metadata_alone_cannot_complete_run(tmp_path: Path) -> None:
    from pokerag.core.hashing import sha256_file
    from pokerag.experiments.identity import build_execution_identity

    spec = make_spec(tmp_path)
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"effective_config": identity["effective_config"]})
    write_json(path / "retrieval.json", {"meta": {"query_ids": ["q1"], "evaluator": "gold"}})
    write_jsonl(path / "per_query.jsonl", [])
    artifacts = {"manifest": "manifest.json", "retrieval": "retrieval.json", "per_query": "per_query.jsonl"}
    write_json(path / "run.json", {
        "status": "complete",
        "kind": "retrieval",
        "execution_sha256": identity["execution_sha256"],
        "execution_identity": identity,
        "artifacts": artifacts,
        "hashes": {key: sha256_file(path / filename) for key, filename in artifacts.items()},
    })
    problems = validate_completed_run(path)
    assert problems
    assert any("per_query" in problem or "usable" in problem for problem in problems)


def test_modified_request_artifact_invalidates_completed_run(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    spec.kind = "generation"
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    _fake_generation_run(path, identity, ["q1"])
    assert validate_completed_run(path) == []
    (path / "requests.jsonl").write_text('{"query_id":"q1","latency_ms":999}\n', encoding="utf-8")
    assert any("hash" in problem for problem in validate_completed_run(path))


def test_manifest_effective_config_must_match_identity(tmp_path: Path) -> None:
    import json
    from pokerag.core.hashing import sha256_file
    from pokerag.experiments.identity import build_execution_identity

    spec = make_spec(tmp_path)
    spec.kind = "generation"
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    _fake_generation_run(path, identity, ["q1"])
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    manifest["extra"]["effective"] = {"bad": True}
    write_json(path / "manifest.json", manifest)
    sidecar = json.loads((path / "run.json").read_text(encoding="utf-8"))
    sidecar["hashes"]["manifest"] = sha256_file(path / "manifest.json")
    write_json(path / "run.json", sidecar)
    assert any("effective config" in problem for problem in validate_completed_run(path))


def test_previous_experiment_result_is_archived(tmp_path: Path) -> None:
    from pokerag.experiments.runner import _preserve
    path = tmp_path / "result.json"
    path.write_text('{"old": true}\n', encoding="utf-8")
    _preserve(path)
    history = list((tmp_path / "history").glob("result-*.json"))
    assert len(history) == 1
    assert history[0].read_text(encoding="utf-8") == '{"old": true}\n'
    _preserve(path)
    assert len(list((tmp_path / "history").glob("result-*.json"))) == 1


def test_legacy_judgments_are_bound_to_one_execution(tmp_path: Path) -> None:
    from pokerag.experiments.evaluate import evaluate_run
    from pokerag.experiments.identity import build_execution_identity

    spec = make_spec(tmp_path)
    spec.kind = "generation"
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    _fake_generation_run(path, identity, ["q1"])
    judgments = tmp_path / "judgments.jsonl"
    write_jsonl(judgments, [{"query_id": "q1", "correct": True, "supported": True}])
    with pytest.raises(ValueError, match="legacy"):
        evaluate_run(
            path,
            judgments_path=judgments,
            allow_legacy_judgments=True,
            legacy_execution_sha256="other-run",
        )


def test_evaluate_experiment_requires_explicit_legacy_execution(tmp_path: Path) -> None:
    from pokerag.experiments.evaluate import evaluate_experiment
    with pytest.raises(ValueError, match="legacy_execution_sha256"):
        evaluate_experiment(tmp_path, allow_legacy_judgments=True)


def test_dev_generation_with_legacy_qrels_is_cost_only(tmp_path: Path) -> None:
    import json
    from pokerag.core.hashing import sha256_file
    from pokerag.experiments.evaluate import evaluate_run
    from pokerag.experiments.identity import build_execution_identity

    prepare_root(tmp_path)
    queries = tmp_path / "queries.jsonl"
    legacy = tmp_path / "legacy.jsonl"
    write_jsonl(queries, [{"query_id": "q1", "text": "one"}])
    write_jsonl(legacy, [{"query_id": "q1", "query": "one", "doc_id": "d1"}])
    spec = ExperimentSpec(
        id="cost",
        title="cost",
        kind="generation",
        stage="dev",
        dataset=DatasetSpec(name="dev", dataset="dev", split="dev", queries=str(queries), qrels=str(legacy)),
        conditions=[ConditionSpec(id="B4", variant="B4", protocol="ladder_generation_v1")],
        seeds=[7],
        fixed={"retrieval_config": "configs/retrieval.qdrant.yaml"},
    )
    plan = expand(spec)[0]
    identity = build_execution_identity(spec, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    _fake_generation_run(path, identity, ["q1"])
    result = evaluate_run(path)
    assert result["kind"] == "generation-cost"
    assert result["result"]["quality_status"] == "not_assessed_legacy_qrels"
    assert result["result"]["metrics"]["correct"] is None
    assert result["result"]["per_query"][0]["query_id"] == "q1"
