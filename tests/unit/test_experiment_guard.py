from __future__ import annotations

from pathlib import Path

import pytest

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold
from pokerag.experiments.guard import authorization_id, locked_dataset_report, enforce_locked_dataset
from pokerag.experiments.identity import build_execution_identity
from pokerag.experiments.runner import run_experiment
from pokerag.experiments.spec import DatasetSpec, ExperimentSpec, expand

ROOT = Path(__file__).resolve().parents[2]


def prepare_root(root: Path) -> None:
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    for name in ("configs", "artifacts/indexes"):
        target = root / name
        source = ROOT / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)


def make_locked(root: Path) -> tuple[ExperimentSpec, dict, Path, Path]:
    prepare_root(root)
    queries = root / "queries.jsonl"
    qrels = root / "qrels.jsonl"
    write_jsonl(queries, [{"query_id": "q1", "text": "one"}])
    write_gold(qrels, [GoldQuery("q1", "one", "test_locked", True, (GoldDoc("d1", (GoldSpan(0, 10, level=1),)),), ("A",))])
    lock_path = root / "test.lock.json"
    auth_path = root / "test.authorization.json"
    lock = {
        "format": "pokerag-benchmark-lock-v1",
        "status": "locked",
        "authorized": True,
        "snapshot": "snap",
        "index_versions": {"heading": "idx"},
        "datasets": {
            "core": {
                "mode": "core-augmented",
                "queries_path": "queries.jsonl",
                "qrels_path": "qrels.jsonl",
                "queries_sha256": sha256_file(queries),
                "qrels_sha256": sha256_file(qrels),
                "counts": {},
                "problems": [],
            }
        },
        "sources": {},
    }
    write_json(lock_path, lock)
    spec = ExperimentSpec(
        id="locked",
        title="locked",
        kind="retrieval",
        stage="final",
        dataset=DatasetSpec(name="core", dataset="core", split="test_locked", queries=str(queries), qrels=str(qrels), lock=str(lock_path)),
        conditions=[{"id": "dense", "variant": "B3", "overrides": {"mode": "dense", "retrieval_config": "configs/retrieval.qdrant.yaml"}}],
        seeds=[7],
    )
    identity = build_execution_identity(spec, expand(spec)[0], root=root)
    effective = identity["effective_config"]
    index_versions = {effective["index"]["strategy"]: effective["index"]["index_version"]}
    lock["index_versions"] = index_versions
    write_json(lock_path, lock)
    entry = {"name": "core", **lock["datasets"]["core"]}
    aid = authorization_id(
        entry,
        protocol="standard_generation_v1",
        code_sha="a" * 40,
        snapshot=lock["snapshot"],
        index_versions=index_versions,
    )
    auth = {
        "format": "pokerag-benchmark-authorization-v1",
        "lock_path": "test.lock.json",
        "lock_sha256": sha256_file(lock_path),
        "authorizations": [
            {
                "authorization_id": aid,
                "dataset": "core",
                **{key: lock["datasets"]["core"][key] for key in ("qrels_sha256", "queries_sha256")},
                "protocol": "standard_generation_v1",
                "code_sha": "a" * 40,
                "snapshot": "snap",
                "index_versions": index_versions,
            }
        ],
    }
    write_json(auth_path, auth)
    return spec, {"token": aid, "lock": lock_path, "auth": auth_path}, queries, qrels


def test_authorized_locked_dataset_and_stage_downgrade(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, _ = make_locked(tmp_path)
    identity = build_execution_identity(spec, expand(spec)[0], root=tmp_path)
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is True, report["problems"]
    downgraded = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="dev",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        protocol="standard_generation_v1",
    )
    assert downgraded["ok"] is False
    assert any("stage final" in problem for problem in downgraded["problems"])
    with pytest.raises(PermissionError):
        enforce_locked_dataset(
            spec,
            root=tmp_path,
            stage="dev",
            authorization_tokens=[info["token"]],
            protocol="standard_generation_v1",
        )
    with pytest.raises(PermissionError):
        run_experiment(spec, root=tmp_path, stage="dev", authorization_tokens=[info["token"]])
    with pytest.raises(PermissionError):
        run_experiment(spec, root=tmp_path, stage="final", authorization_tokens=["wrong"])


def test_wrong_token_and_qrels_mismatch_are_rejected(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, queries, qrels = make_locked(tmp_path)
    identity = build_execution_identity(spec, expand(spec)[0], root=tmp_path)
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=["wrong"],
        effective_config=identity["effective_config"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("token" in problem for problem in report["problems"])

    qrels.write_text(qrels.read_text(encoding="utf-8").replace("q1", "q2"), encoding="utf-8")
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("qrels" in problem for problem in report["problems"])


def test_unrelated_dataset_path_is_rejected(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, qrels = make_locked(tmp_path)
    other = tmp_path / "other-qrels.jsonl"
    other.write_text(qrels.read_text(encoding="utf-8"), encoding="utf-8")
    spec.dataset.qrels = str(other)
    identity = build_execution_identity(spec, expand(spec)[0], root=tmp_path)
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("dataset path" in problem for problem in report["problems"])
