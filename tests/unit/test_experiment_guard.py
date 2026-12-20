from __future__ import annotations

from pathlib import Path

import pytest

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold
from pokerag.experiments.guard import (
    authorization_id,
    authorization_payload,
    enforce_locked_dataset,
    locked_dataset_report,
)
from pokerag.experiments.identity import build_execution_identity
from pokerag.experiments.preflight import preflight
from pokerag.experiments.runner import run_experiment
from pokerag.experiments.spec import ConditionSpec, DatasetSpec, ExperimentSpec, expand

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
    lock["snapshot"] = effective["index"]["snapshot"]
    write_json(lock_path, lock)
    identity = build_execution_identity(spec, expand(spec)[0], root=root)
    effective = identity["effective_config"]
    index_versions = {effective["index"]["strategy"]: effective["index"]["index_version"]}
    entry = {"name": "core", **lock["datasets"]["core"]}
    auth_payload = authorization_payload(
        entry,
        protocol="standard_generation_v1",
        code_sha="a" * 40,
        snapshot=lock["snapshot"],
        index_versions=index_versions,
        effective_config_sha256=[identity["effective_config_sha256"]],
        execution_sha256=[identity["execution_sha256"]],
    )
    aid = authorization_id(auth_payload)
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
                "snapshot": lock["snapshot"],
                "index_versions": index_versions,
                "effective_config_sha256": [identity["effective_config_sha256"]],
                "execution_sha256": [identity["execution_sha256"]],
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
        execution_sha256=identity["execution_sha256"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is True, report["problems"]
    downgraded = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="dev",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        execution_sha256=identity["execution_sha256"],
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
            execution_sha256=identity["execution_sha256"],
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
        execution_sha256=identity["execution_sha256"],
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
        execution_sha256=identity["execution_sha256"],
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
        execution_sha256=identity["execution_sha256"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("dataset path" in problem for problem in report["problems"])


def test_unauthorized_effective_config_change_is_rejected(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, _ = make_locked(tmp_path)
    plan = expand(spec)[0]
    changed = plan.model_copy(update={"overrides": {**plan.overrides, "mode": "bm25"}})
    identity = build_execution_identity(spec, changed, root=tmp_path)
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        execution_sha256=identity["execution_sha256"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("authorization" in problem or "execution" in problem for problem in report["problems"])


def test_locked_input_cannot_be_relabelled_as_dev(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, qrels = make_locked(tmp_path)
    default = tmp_path / "data/benchmark/qrels/test.lock.json"
    default.parent.mkdir(parents=True)
    default.write_text(info["lock"].read_text(encoding="utf-8"), encoding="utf-8")
    relabelled = spec.model_copy(update={"dataset": spec.dataset.model_copy(update={"lock": None, "split": "dev"}), "stage": "dev"})
    report = locked_dataset_report(
        relabelled,
        root=tmp_path,
        stage="dev",
        authorization_tokens=[info["token"]],
    )
    assert report["locked"] is True
    assert report["ok"] is False
    assert any("stage final" in problem for problem in report["problems"])


def test_blocked_condition_does_not_block_authorized_condition(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, _ = make_locked(tmp_path)
    spec.conditions.append(
        ConditionSpec(id="blocked-b5", variant="B5", status="blocked", reason="adapter belum siap")
    )
    report = preflight(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=[info["token"]],
    )
    by_key = {entry["condition_id"]: entry for entry in report["matrix"]}
    assert by_key["dense"]["ready"] is True
    assert by_key["blocked-b5"]["ready"] is False
    assert report["dataset"]["ok"] is True
    assert report["ok"] is True


def test_authorization_id_is_recomputed_from_canonical_payload(tmp_path: Path, monkeypatch) -> None:
    import json
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, _ = make_locked(tmp_path)
    identity = build_execution_identity(spec, expand(spec)[0], root=tmp_path)
    auth = json.loads(info["auth"].read_text(encoding="utf-8"))
    auth["authorizations"][0]["authorization_id"] = "0" * 64
    write_json(info["auth"], auth)
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=["0" * 64],
        effective_config=identity["effective_config"],
        execution_sha256=identity["execution_sha256"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("authorization_id" in problem for problem in report["problems"])


def test_effective_config_only_authorization_is_rejected(tmp_path: Path, monkeypatch) -> None:
    import json

    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, _ = make_locked(tmp_path)
    identity = build_execution_identity(spec, expand(spec)[0], root=tmp_path)
    auth = json.loads(info["auth"].read_text(encoding="utf-8"))
    record = auth["authorizations"][0]
    record["execution_sha256"] = []
    payload = authorization_payload(
        {"name": "core", **json.loads(info["lock"].read_text(encoding="utf-8"))["datasets"]["core"]},
        protocol=record["protocol"],
        code_sha=record["code_sha"],
        snapshot=record["snapshot"],
        index_versions=record["index_versions"],
        effective_config_sha256=record["effective_config_sha256"],
        execution_sha256=[],
    )
    record["authorization_id"] = authorization_id(payload)
    write_json(info["auth"], auth)
    report = locked_dataset_report(
        spec,
        root=tmp_path,
        stage="final",
        authorization_tokens=[record["authorization_id"]],
        effective_config=identity["effective_config"],
        execution_sha256=identity["execution_sha256"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("execution identity" in problem for problem in report["problems"])


def test_limit_change_cannot_inherit_authorization(tmp_path: Path, monkeypatch) -> None:
    import pokerag.experiments.guard as guard

    monkeypatch.setattr(guard, "git_state", lambda root: ("a" * 40, False))
    spec, info, _, _ = make_locked(tmp_path)
    limited = spec.model_copy(update={"limit": 1})
    identity = build_execution_identity(limited, expand(limited)[0], root=tmp_path)
    report = locked_dataset_report(
        limited,
        root=tmp_path,
        stage="final",
        authorization_tokens=[info["token"]],
        effective_config=identity["effective_config"],
        execution_sha256=identity["execution_sha256"],
        protocol="standard_generation_v1",
    )
    assert report["ok"] is False
    assert any("authorization" in problem for problem in report["problems"])


def test_snapshot_name_resolves_only_to_locked_id(tmp_path):
    from pokerag.experiments.guard import _snapshot_matches

    lock = {"snapshot": "digest", "snapshot_name": "corpus"}
    manifest = tmp_path / "artifacts/raw/manifests/snapshot.json"
    manifest.parent.mkdir(parents=True)
    assert not _snapshot_matches("corpus", lock, tmp_path)
    write_json(manifest, {"name": "corpus", "snapshot_id": "digest"})
    assert _snapshot_matches("corpus", lock, tmp_path)
    assert _snapshot_matches("digest", lock, tmp_path)
    assert not _snapshot_matches("other", lock, tmp_path)
    write_json(manifest, {"name": "corpus", "snapshot_id": "changed"})
    assert not _snapshot_matches("corpus", lock, tmp_path)
