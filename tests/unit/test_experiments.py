from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.experiments.identity import (
    build_execution_identity,
    experiment_identity,
    find_execution,
    run_dir,
)
from pokerag.experiments.preflight import preflight
from pokerag.experiments.runner import run_experiment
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


def dataset(tmp_path: Path) -> tuple[Path, Path]:
    queries = tmp_path / "queries.jsonl"
    qrels = tmp_path / "qrels.jsonl"
    write_jsonl(queries, [{"query_id": "q1", "text": "one"}, {"query_id": "q2", "text": "two"}])
    write_gold(qrels, [
        GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d1", (GoldSpan(0, 10, level=2),)),), ("A",)),
        GoldQuery("q2", "two", "single_hop", True, (GoldDoc("d2", (GoldSpan(0, 10, level=1),)),), ("A",)),
    ])
    return queries, qrels


def spec(tmp_path: Path, *, kind: str = "retrieval", conditions=None, id: str = "test-exp") -> ExperimentSpec:
    prepare_root(tmp_path)
    queries, qrels = dataset(tmp_path)
    return ExperimentSpec(
        id=id,
        title=id,
        kind=kind,
        stage="dev",
        dataset=DatasetSpec(name="dev", dataset="dev", split="dev", queries=str(queries), qrels=str(qrels)),
        conditions=conditions or [ConditionSpec(id="dense", variant="B3", overrides={"mode": "dense", "retrieval_config": "configs/retrieval.qdrant.yaml"})],
        seeds=[7],
    )


def test_execution_identity_is_stable_and_experiment_identity_differs(tmp_path: Path) -> None:
    exp = spec(tmp_path)
    plan = expand(exp)[0]
    one = build_execution_identity(exp, plan, root=tmp_path)
    two = build_execution_identity(exp, plan, root=tmp_path)
    assert one["execution_sha256"] == two["execution_sha256"]
    other = plan.model_copy(update={"overrides": {**plan.overrides, "mode": "bm25"}})
    changed = build_execution_identity(exp, other, root=tmp_path)
    assert changed["execution_sha256"] != one["execution_sha256"]
    assert experiment_identity(exp, plan, one["execution_sha256"])["experiment_sha256"] != experiment_identity(
        exp.model_copy(update={"id": "other"}), plan, one["execution_sha256"]
    )["experiment_sha256"]


def test_preflight_is_read_only_and_reports_conditions(tmp_path: Path) -> None:
    exp = spec(tmp_path)
    report = preflight(exp, root=tmp_path)
    assert report["ok"] is True
    assert report["summary"]["ready"] == 1
    assert not (tmp_path / "artifacts/experiments").exists()


def test_missing_b5_does_not_block_b4(tmp_path: Path) -> None:
    exp = spec(
        tmp_path,
        kind="generation",
        conditions=[
            ConditionSpec(id="B4", variant="B4", protocol="ladder_generation_v1"),
            ConditionSpec(id="B5", variant="B5", status="blocked", reason="missing adapter"),
        ],
    )
    report = preflight(exp, root=tmp_path)
    by_key = {entry["key"]: entry for entry in report["matrix"]}
    assert by_key["B4-s7"]["ready"] is True
    assert by_key["B5-s7"]["ready"] is False
    assert report["ok"] is True


def test_final_is_refused_without_lock_or_authorization(tmp_path: Path) -> None:
    exp = spec(tmp_path)
    exp.stage = "final"
    with pytest.raises(RuntimeError):
        run_experiment(exp, root=tmp_path)
    assert not (tmp_path / "artifacts/experiments/test-exp").exists()


def _fake_retrieval_run(path: Path, identity: dict) -> None:
    from pokerag.core.hashing import sha256_file
    from pokerag.core.jsonl import write_jsonl

    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"effective_config": identity.get("effective_config")})
    write_json(path / "retrieval.json", {
        "meta": {"query_ids": identity["dataset"]["query_ids"], "evaluator": "legacy", "query_ids": identity["dataset"]["query_ids"]},
        "modes": {"dense": {"per_query": [
            {"query_id": "q1", "top_hits": [{"chunk_id": "c1"}]},
            {"query_id": "q2", "top_hits": [{"chunk_id": "c2"}]},
        ]}},
    })
    write_jsonl(path / "per_query.jsonl", [])
    artifacts = {"manifest": "manifest.json", "retrieval": "retrieval.json", "per_query": "per_query.jsonl"}
    write_json(path / "run.json", {
        "format": "pokerag-execution-run-v1",
        "status": "complete",
        "kind": "retrieval",
        "execution_sha256": identity["execution_sha256"],
        "execution_identity": identity,
        "artifacts": artifacts,
        "hashes": {key: sha256_file(path / filename) for key, filename in artifacts.items()},
    })


def test_completed_run_is_reused_across_experiments(tmp_path: Path) -> None:
    first = spec(tmp_path, id="first")
    plan = expand(first)[0]
    identity = build_execution_identity(first, plan, root=tmp_path)
    path = run_dir(tmp_path, identity["execution_sha256"])
    _fake_retrieval_run(path, identity)
    assert find_execution(tmp_path, identity["execution_sha256"]) == path

    second = spec(tmp_path, id="second")
    report = preflight(second, root=tmp_path)
    assert report["matrix"][0]["reuse_path"] == str(path)
    result = run_experiment(second, root=tmp_path)
    assert result["result"]["reused"] == 1
    assert result["result"]["executed"] == 0


def test_partial_failure_continues_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = spec(
        tmp_path,
        conditions=[
            ConditionSpec(id="bad", variant="B3", overrides={"mode": "dense", "retrieval_config": "configs/retrieval.qdrant.yaml"}),
            ConditionSpec(id="good", variant="B3", overrides={"mode": "bm25", "retrieval_config": "configs/retrieval.qdrant.yaml"}),
        ],
    )
    import pokerag.experiments.runner as runner

    def fake(spec_arg, plan_arg, identity, root):
        if plan_arg.condition_id == "bad":
            raise RuntimeError("synthetic failure")
        path = run_dir(root, identity["execution_sha256"])
        _fake_retrieval_run(path, identity)
        return path

    monkeypatch.setattr(runner, "_run_retrieval", fake)
    result = run_experiment(exp, root=tmp_path)
    assert result["result"]["failed"] == 1
    assert result["result"]["executed"] == 1


def test_b0_identity_does_not_claim_an_index_version(tmp_path: Path) -> None:
    exp = spec(tmp_path, kind="generation", conditions=[ConditionSpec(id="B0", variant="B0", protocol="ladder_generation_v1")])
    plan = expand(exp)[0]
    identity = build_execution_identity(exp, plan, root=tmp_path)
    effective = identity["effective_config"]
    assert effective["retrieval"]["mode"] == "off"
    assert effective["corpus"]["index_version"] is None


def test_all_experiment_specs_load_with_machine_readable_status() -> None:
    from pokerag.experiments.spec import load_spec

    paths = sorted((ROOT / "configs/experiments").glob("*.yaml"))
    assert paths
    statuses: set[str] = set()
    for path in paths:
        spec = load_spec(path)
        plans = expand(spec)
        assert plans, path
        for plan in plans:
            assert plan.status in {"active", "provisional", "blocked"}
            statuses.add(plan.status)
    assert {"active", "provisional"}.issubset(statuses)
