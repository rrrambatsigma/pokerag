"""Locked-dataset authorization and identity binding.

The guard is deliberately independent of the CLI. Preflight, run_experiment,
and Python/notebook callers all go through the same function.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from pokerag.bench.materialize import verify_lock
from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json
from pokerag.bench.manifest import git_state
from pokerag.experiments.spec import ExperimentSpec, RunPlan

LOCKED_SPLITS = {"test_locked", "locked", "test", "final"}


def resolve(root: str | Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (Path(root).resolve() / path)


def default_lock_path(root: str | Path = ".") -> Path:
    return Path(root).resolve() / "data/benchmark/qrels/test.lock.json"


def _matches_default_lock(spec: ExperimentSpec, root: str | Path) -> bool:
    lock_path = default_lock_path(root)
    if not lock_path.is_file():
        return False
    try:
        lock = read_json(lock_path)
    except Exception:
        return False
    qrels = resolve(root, spec.dataset.qrels)
    queries = resolve(root, spec.dataset.queries)
    for entry in (lock.get("datasets") or {}).values():
        entry_qrels = resolve(root, entry.get("qrels_path", ""))
        entry_queries = resolve(root, entry.get("queries_path", ""))
        if entry_qrels == qrels or entry_queries == queries:
            return True
        if qrels.is_file() and sha256_file(qrels) == entry.get("qrels_sha256"):
            return True
        if queries.is_file() and sha256_file(queries) == entry.get("queries_sha256"):
            return True
    return False


def is_locked(spec: ExperimentSpec, root: str | Path = ".") -> bool:
    return (
        bool(spec.dataset.lock)
        or spec.dataset.split in LOCKED_SPLITS
        or _matches_default_lock(spec, root)
    )


def authorization_path(lock_path: str | Path) -> Path:
    lock = Path(lock_path)
    name = lock.name
    if name.endswith(".lock.json"):
        return lock.with_name(name[: -len(".lock.json")] + ".authorization.json")
    return lock.with_name(lock.stem + ".authorization.json")


def authorization_payload(
    entry: Mapping[str, Any],
    *,
    protocol: str,
    code_sha: str,
    snapshot: str | None,
    index_versions: Mapping[str, str],
    effective_config_sha256: Iterable[str] = (),
    execution_sha256: Iterable[str] = (),
) -> dict:
    return {
        "dataset": entry.get("name") or entry.get("mode"),
        "qrels_sha256": entry.get("qrels_sha256"),
        "queries_sha256": entry.get("queries_sha256"),
        "protocol": protocol,
        "code_sha": code_sha,
        "snapshot": snapshot,
        "index_versions": dict(sorted(index_versions.items())),
        "effective_config_sha256": sorted(set(effective_config_sha256)),
        "execution_sha256": sorted(set(execution_sha256)),
    }


def authorization_id(payload: Mapping[str, Any]) -> str:
    return sha256_json(payload)


def _entry_for(spec: ExperimentSpec, root: Path, lock: Mapping[str, Any]) -> tuple[str | None, dict | None]:
    qrels = resolve(root, spec.dataset.qrels)
    queries = resolve(root, spec.dataset.queries)
    for name, entry in (lock.get("datasets") or {}).items():
        entry_qrels = resolve(root, entry["qrels_path"])
        entry_queries = resolve(root, entry["queries_path"])
        if entry_qrels == qrels and entry_queries == queries:
            return name, dict(entry)
    return None, None


def _expected_snapshot(effective: Mapping[str, Any] | None) -> str | None:
    if not effective:
        return None
    if effective.get("kind") == "retrieval":
        return (effective.get("index") or {}).get("snapshot")
    return (effective.get("corpus") or {}).get("snapshot")


def _snapshot_matches(expected: str, lock: Mapping[str, Any], root: Path) -> bool:
    if expected == lock.get("snapshot"):
        return True
    # Effective configs use the snapshot name; locks bind its immutable ID.
    if expected != lock.get("snapshot_name"):
        return False
    path = root / "artifacts/raw/manifests/snapshot.json"
    if not path.is_file():
        return False
    manifest = read_json(path)
    return (
        manifest.get("name") == expected
        and manifest.get("snapshot_id") == lock.get("snapshot")
    )


def _expected_index(effective: Mapping[str, Any] | None) -> dict[str, str]:
    if not effective:
        return {}
    if effective.get("kind") == "retrieval":
        index = effective.get("index") or {}
        version = index.get("index_version")
        strategy = index.get("strategy")
        return {strategy: version} if strategy and version else {}
    corpus = effective.get("corpus") or {}
    retrieval = effective.get("retrieval") or {}
    version = corpus.get("index_version")
    strategy = retrieval.get("strategy")
    if version is None:
        # B0/B1 do not use retrieval; no index identity may be claimed.
        return {}
    return {strategy: version} if strategy else {}


def locked_dataset_report(
    spec: ExperimentSpec,
    *,
    root: str | Path = ".",
    stage: str | None = None,
    authorization_tokens: Iterable[str] | None = None,
    effective_config: Mapping[str, Any] | None = None,
    execution_sha256: str | None = None,
    protocol: str | None = None,
) -> dict:
    root = Path(root).resolve()
    stage = stage or spec.stage
    tokens = [str(item) for item in (authorization_tokens or []) if item]
    if not is_locked(spec, root):
        return {
            "locked": False,
            "ok": True,
            "problems": [],
            "lock_path": None,
            "authorization_path": None,
            "lock_sha256": None,
            "entry": None,
            "authorization_ids": [],
        }
    problems: list[str] = []
    if not spec.dataset.lock:
        found = default_lock_path(root)
        if not found.is_file():
            problems.append("locked dataset tanpa lock path")
            return {
                "locked": True,
                "ok": False,
                "problems": problems,
                "lock_path": None,
                "authorization_path": None,
                "lock_sha256": None,
                "entry": None,
                "authorization_ids": [],
            }
        spec = spec.model_copy(update={"dataset": spec.dataset.model_copy(update={"lock": str(found)})})
        # Re-enter with the known default lock path.
        return locked_dataset_report(
            spec,
            root=root,
            stage=stage,
            authorization_tokens=authorization_tokens,
            effective_config=effective_config,
            execution_sha256=execution_sha256,
            protocol=protocol,
        )
    lock_path = resolve(root, spec.dataset.lock)
    if not lock_path.is_file():
        problems.append(f"lock tidak ada: {lock_path}")
        return {
            "locked": True,
            "ok": False,
            "problems": problems,
            "lock_path": str(lock_path),
            "authorization_path": str(authorization_path(lock_path)),
            "lock_sha256": None,
            "entry": None,
            "authorization_ids": [],
        }
    lock_hash = sha256_file(lock_path)
    lock = read_json(lock_path)
    problems.extend(verify_materialized_artifacts(lock_path, root))
    snapshot_manifest_path = root / "artifacts/raw/manifests/snapshot.json"
    if snapshot_manifest_path.is_file():
        snapshot_manifest = read_json(snapshot_manifest_path)
        if lock.get("snapshot") and lock.get("snapshot") != snapshot_manifest.get("snapshot_id"):
            problems.append("lock snapshot tidak cocok dengan manifest snapshot")
    for strategy, version in (lock.get("index_versions") or {}).items():
        manifest = root / "artifacts/indexes" / strategy / "manifest.json"
        if not manifest.is_file():
            problems.append(f"index manifest tidak ada: {strategy}")
        elif read_json(manifest).get("index_version") != version:
            problems.append(f"index version lock tidak cocok: {strategy}")
    entry_name, entry = _entry_for(spec, root, lock)
    if entry is None:
        problems.append("dataset path tidak cocok dengan entry lock mana pun")
    if lock.get("status") != "locked":
        problems.append(f"status lock belum locked: {lock.get('status')}")
    if stage != "final":
        problems.append("locked test hanya boleh dieksekusi pada stage final")
    code_sha, code_dirty = git_state(root)
    if code_sha is None or code_dirty is None:
        problems.append("git state tidak diketahui")
    elif code_dirty:
        problems.append("working tree kotor")
    auth_path = authorization_path(lock_path)
    authorizations: list[dict] = []
    if not auth_path.is_file():
        problems.append(f"authorization file tidak ada: {auth_path}")
    else:
        auth = read_json(auth_path)
        if auth.get("lock_sha256") != lock_hash:
            problems.append("authorization terikat ke lock hash yang berbeda")
        authorizations = list(auth.get("authorizations") or [])
    matching: list[dict] = []
    if entry is not None:
        qrels_hash = sha256_file(resolve(root, spec.dataset.qrels))
        queries_hash = sha256_file(resolve(root, spec.dataset.queries))
        if entry.get("qrels_sha256") != qrels_hash:
            problems.append("qrels hash tidak cocok dengan lock")
        if entry.get("queries_sha256") != queries_hash:
            problems.append("queries hash tidak cocok dengan lock")
        expected_index = _expected_index(effective_config)
        expected_config_sha = sha256_json(dict(effective_config)) if effective_config else None
        expected_snapshot = _expected_snapshot(effective_config)
        if expected_snapshot and lock.get("snapshot") and not _snapshot_matches(expected_snapshot, lock, root):
            problems.append("effective snapshot tidak cocok dengan lock")
        for candidate in authorizations:
            if candidate.get("dataset") != entry_name:
                continue
            if candidate.get("qrels_sha256") != qrels_hash:
                continue
            if candidate.get("queries_sha256") != queries_hash:
                continue
            if protocol is not None and candidate.get("protocol") != protocol:
                continue
            if candidate.get("code_sha") != code_sha:
                continue
            if candidate.get("snapshot") != lock.get("snapshot"):
                continue
            candidate_index = candidate.get("index_versions") or {}
            if candidate_index != expected_index:
                continue
            approved_exec = sorted(str(item) for item in (candidate.get("execution_sha256") or []))
            approved_config = sorted(str(item) for item in (candidate.get("effective_config_sha256") or []))
            if not approved_exec:
                # Effective config alone does not cover the dataset limit and
                # query selection, so an execution identity must be approved.
                problems.append("authorization tidak mengikat execution identity")
                continue
            if execution_sha256 is None:
                problems.append("execution identity tidak diberikan untuk authorization")
                continue
            if execution_sha256 not in approved_exec:
                continue
            if approved_config and (expected_config_sha is None or expected_config_sha not in approved_config):
                continue
            canonical = authorization_payload(
                {"name": entry_name, **entry},
                protocol=str(candidate.get("protocol") or ""),
                code_sha=str(code_sha or ""),
                snapshot=lock.get("snapshot"),
                index_versions=candidate_index,
                effective_config_sha256=approved_config,
                execution_sha256=approved_exec,
            )
            if candidate.get("authorization_id") != authorization_id(canonical):
                problems.append("authorization_id tidak konsisten dengan payload kanonik")
                continue
            matching.append(candidate)
        if not matching:
            problems.append("tidak ada authorization yang cocok untuk dataset/protocol/code")
        elif tokens and not any(item.get("authorization_id") in tokens for item in matching):
            problems.append("token otorisasi tidak cocok")
        elif not tokens:
            problems.append("token otorisasi final tidak diberikan")
    return {
        "locked": True,
        "ok": not problems,
        "problems": problems,
        "lock_path": str(lock_path),
        "authorization_path": str(auth_path),
        "lock_sha256": lock_hash,
        "entry": entry_name,
        "authorization_ids": sorted({str(item.get("authorization_id")) for item in matching}),
    }


def enforce_locked_dataset(
    spec: ExperimentSpec,
    *,
    root: str | Path = ".",
    stage: str | None = None,
    authorization_tokens: Iterable[str] | None = None,
    effective_configs: Mapping[str, Mapping[str, Any]] | None = None,
    execution_sha256: str | None = None,
    protocol: str | None = None,
) -> dict:
    """Raise before any execution when a locked dataset is not authorized."""
    if not is_locked(spec, root):
        return locked_dataset_report(spec, root=root, stage=stage)
    report = locked_dataset_report(
        spec,
        root=root,
        stage=stage,
        authorization_tokens=authorization_tokens,
        effective_config=next(iter(effective_configs.values())) if effective_configs else None,
        execution_sha256=execution_sha256,
        protocol=protocol,
    )
    if not report["ok"]:
        raise PermissionError("locked dataset belum diotorisasi: " + "; ".join(report["problems"]))
    return report


def verify_materialized_artifacts(lock_path: str | Path, root: str | Path = ".") -> list[str]:
    return verify_lock(Path(lock_path), root=Path(root))
