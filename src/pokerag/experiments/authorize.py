"""Prepare explicit final-run authorizations without running inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pokerag.bench.manifest import git_state
from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import read_json, write_json
from pokerag.experiments.guard import (
    _entry_for, _expected_index, authorization_id, authorization_path,
    authorization_payload, locked_dataset_report, verify_materialized_artifacts,
)
from pokerag.experiments.identity import build_execution_identity
from pokerag.experiments.preflight import preflight
from pokerag.experiments.spec import expand, load_spec


def prepare(paths, root, *, issue=False):
    root = Path(root).resolve()
    code, dirty = git_state(root)
    if not code or dirty is not False:
        raise ValueError("Commit configuration changes before preparing authorization")
    batches = {}
    checks = []
    for path in paths:
        spec = load_spec(path, root=root)
        if spec.stage != "final" or not spec.dataset.lock:
            raise ValueError(f"{path}: final spec with explicit lock required")
        lock_path = Path(spec.dataset.lock).resolve()
        lock = read_json(lock_path)
        if lock.get("status") != "locked":
            raise ValueError(f"{lock_path}: benchmark must be explicitly frozen first")
        problems = verify_materialized_artifacts(lock_path, root)
        if problems:
            raise ValueError(str(problems))
        name, entry = _entry_for(spec, root, lock)
        if entry is None:
            raise ValueError(f"{path}: dataset not in lock")
        batch = batches.setdefault(lock_path, {})
        report = preflight(spec, root=root)
        rows = {row["key"]: row for row in report["matrix"]}
        for plan in expand(spec):
            if plan.status != "active":
                continue
            row = rows[plan.key]
            guard = row.get("guard") or {}
            allowed = {
                "authorization file tidak ada: " + str(authorization_path(lock_path)),
                "authorization terikat ke lock hash yang berbeda",
                "tidak ada authorization yang cocok untuk dataset/protocol/code",
                "token otorisasi final tidak diberikan",
            }
            failures = [r for r in row["reasons"] if r not in allowed]
            failures += [r for r in report["dataset"]["problems"] if r not in allowed]
            if failures or not guard:
                raise ValueError(f"{path} {plan.key}: {failures or row['reasons']}")
            identity = build_execution_identity(spec, plan, root=root)
            payload = authorization_payload(
                {**entry, "name": name}, protocol=plan.protocol,
                code_sha=code, snapshot=lock.get("snapshot"),
                index_versions=_expected_index(identity["effective_config"]),
                effective_config_sha256=[identity["effective_config_sha256"]],
                execution_sha256=[identity["execution_sha256"]],
            )
            token = authorization_id(payload)
            batch[token] = {**payload, "authorization_id": token}
            checks.append((spec, plan, identity, token))
    if not checks:
        raise ValueError("No active runs selected")
    result = []
    for lock_path, batch in batches.items():
        target = authorization_path(lock_path)
        digest = sha256_file(lock_path)
        old = read_json(target) if target.exists() else {}
        if old.get("lock_sha256") == digest:
            for item in old.get("authorizations", []):
                if item.get("code_sha") == code:
                    batch.setdefault(item["authorization_id"], item)
        payload = {"lock_sha256": digest, "authorizations": list(batch.values())}
        result.append({"path": str(target), **payload})
    if issue:
        backups = {}
        try:
            for item in result:
                target = Path(item["path"])
                backups[target] = target.read_bytes() if target.exists() else None
                write_json(target, {k: v for k, v in item.items() if k != "path"})
            for spec, plan, identity, token in checks:
                report = locked_dataset_report(
                    spec, root=root, authorization_tokens=[token],
                    effective_config=identity["effective_config"],
                    execution_sha256=identity["execution_sha256"], protocol=plan.protocol,
                )
                if not report["ok"]:
                    raise ValueError(str(report["problems"]))
        except Exception:
            for target, backup in backups.items():
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(backup)
            raise
    return {"issued": issue, "files": result, "runs": [
        {"spec": spec.id, "run": plan.key, "authorization_id": token}
        for spec, plan, _, token in checks
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specs", nargs="+")
    parser.add_argument("--root", default=".")
    parser.add_argument("--issue", action="store_true",
                        help="Explicitly issue authorization for the selected frozen specs")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.specs, args.root, issue=args.issue), indent=2))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
