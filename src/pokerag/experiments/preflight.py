"""Read-only preflight checks for an experiment matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pokerag.bench.manifest import git_state
from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, read_jsonl
from pokerag.eval.qrels import load_gold
from pokerag.experiments.adapters import adapter_readiness
from pokerag.experiments.guard import is_locked, locked_dataset_report
from pokerag.experiments.identity import (
    resolve,
    build_execution_identity,
    experiment_identity,
    find_execution,
    query_ids,
    run_dir,
)
from pokerag.experiments.spec import ExperimentSpec, RunPlan, estimated_calls, expand


def _qrels_kind(path: Path) -> str:
    first = next(iter(read_jsonl(path)), None)
    if first is None:
        return "empty"
    return "gold" if "gold" in first else "legacy"


def _dataset_checks(spec: ExperimentSpec, root: Path) -> dict:
    queries = resolve(root, spec.dataset.queries)
    qrels = resolve(root, spec.dataset.qrels)
    problems: list[str] = []
    if not queries.is_file():
        problems.append(f"queries tidak ada: {queries}")
        return {"ok": False, "problems": problems}
    if not qrels.is_file():
        problems.append(f"qrels tidak ada: {qrels}")
        return {"ok": False, "problems": problems}
    ids = query_ids(queries)
    if spec.limit is not None:
        ids = ids[: spec.limit]
    kind = _qrels_kind(qrels)
    qrel_ids: list[str] = []
    answerable = unanswerable = skipped = gold_docs = gold_spans = 0
    pool_info = None
    if spec.dataset.pool_qrels:
        pool = resolve(root, spec.dataset.pool_qrels)
        if not pool.is_file():
            problems.append(f"pool qrels tidak ada: {pool}")
        else:
            pool_info = {"path": str(pool), "sha256": sha256_file(pool)}
    if kind == "gold":
        golds = load_gold(qrels)
        qrel_ids = [gold.query_id for gold in golds]
        answerable = sum(1 for gold in golds if gold.answerable)
        unanswerable = sum(1 for gold in golds if not gold.answerable)
        skipped = sum(1 for gold in golds if gold.answerable and not gold.gold)
        gold_docs = sum(len(gold.gold) for gold in golds)
        gold_spans = sum(len(doc.spans) for gold in golds for doc in gold.gold)
        if spec.limit is not None:
            keep = set(ids)
            qrel_ids = [query_id for query_id in qrel_ids if query_id in keep]
        if qrel_ids != ids:
            problems.append("urutan atau isi query_id qrels tidak cocok dengan queries")
    else:
        qrel_ids = [str(row.get("query_id") or "") for row in read_jsonl(qrels)]
        if spec.limit is not None:
            qrel_ids = qrel_ids[: spec.limit]
        if qrel_ids != ids:
            problems.append("urutan atau isi query_id qrels legacy tidak cocok dengan queries")
        answerable = unanswerable = skipped = gold_docs = gold_spans = None
    if spec.dataset.lock:
        lock = resolve(root, spec.dataset.lock)
        if not lock.is_file():
            problems.append(f"lock tidak ada: {lock}")
        else:
            payload = read_json(lock)
            for key, entry in payload.get("datasets", {}).items():
                qpath = Path(entry["qrels_path"])
                if not qpath.is_absolute():
                    qpath = root / qpath
                if qpath.is_file() and sha256_file(qpath) != entry["qrels_sha256"]:
                    problems.append(f"lock {key}: qrels hash tidak cocok")
    return {
        "ok": not problems,
        "problems": problems,
        "queries": str(queries),
        "qrels": str(qrels),
        "qrels_kind": kind,
        "query_count": len(ids),
        "query_ids_sha256": sha256_json(ids),
        "answerable": answerable,
        "unanswerable": unanswerable,
        "skipped": skipped,
        "gold_docs": gold_docs,
        "gold_spans": gold_spans,
        "queries_sha256": sha256_file(queries),
        "qrels_sha256": sha256_file(qrels),
        "pool_qrels": pool_info,
    }


def preflight(
    spec: ExperimentSpec,
    *,
    root: str | Path = ".",
    stage: str | None = None,
    include_provisional: bool = False,
    authorization_tokens: list[str] | None = None,
) -> dict:
    root = Path(root).resolve()
    stage = stage or spec.stage
    matrix = expand(spec)
    dataset = _dataset_checks(spec, root)
    code_sha, code_dirty = git_state(root)
    lock = None
    lock_path = resolve(root, spec.dataset.lock) if spec.dataset.lock else None
    if lock_path and lock_path.is_file():
        lock = read_json(lock_path)
    if stage == "final" and not spec.dataset.lock:
        dataset["problems"].append("final membutuhkan lock manifest")
    if is_locked(spec, root) and not spec.dataset.lock:
        dataset["problems"].append("locked dataset tanpa lock path")
    if is_locked(spec, root) and stage != "final":
        dataset["problems"].append("locked test hanya boleh dieksekusi pada stage final")
    dataset["ok"] = not dataset["problems"]

    entries: list[dict] = []
    ready = 0
    blocked = 0
    for plan in matrix:
        status = plan.status
        reasons: list[str] = []
        if status == "blocked":
            reasons.append(plan.reason or "condition blocked")
        elif status == "provisional" and not include_provisional:
            reasons.append(plan.reason or "condition provisional")
        execution_sha = None
        identity_error = None
        guard = None
        adapter = None
        try:
            adapter = adapter_readiness(
                root,
                ladder_path=plan.overrides.get("ladder", "configs/ladder.yaml"),
                variant=plan.variant,
                seed=int(plan.seed if plan.seed is not None else spec.seeds[0]),
            )
            if adapter.get("required") and not adapter.get("ok"):
                reasons.extend(adapter.get("problems") or ["adapter belum siap"])
            identity = build_execution_identity(spec, plan, root=root)
            execution_sha = identity["execution_sha256"]
            guard = locked_dataset_report(
                spec,
                root=root,
                stage=stage,
                authorization_tokens=authorization_tokens,
                effective_config=identity.get("effective_config"),
                execution_sha256=identity.get("execution_sha256"),
                protocol=plan.protocol,
            )
            if not guard["ok"]:
                reasons.extend(guard["problems"])
                if guard["locked"] and plan.status == "active":
                    dataset["problems"].extend(guard["problems"])
                    dataset["ok"] = False
        except Exception as error:  # preflight reports, it does not hide
            identity_error = str(error)
            reasons.append(identity_error)
        reuse = find_execution(root, execution_sha) if execution_sha else None
        if status == "active" and not reasons:
            ready += 1
        else:
            blocked += 1
        entries.append(
            {
                **plan.model_dump(),
                "key": plan.key,
                "execution_sha256": execution_sha,
                "execution_dir": str(run_dir(root, execution_sha)) if execution_sha else None,
                "reuse_path": str(reuse) if reuse else None,
                "guard": guard,
                "adapter": adapter,
                "ready": status == "active" and not reasons,
                "reasons": reasons,
            }
        )
    dataset["problems"] = list(dict.fromkeys(dataset["problems"]))
    return {
        "format": "pokerag-experiment-preflight-v1",
        "experiment_id": spec.id,
        "stage": stage,
        "kind": spec.kind,
        "dry_run": True,
        "code_sha": code_sha,
        "code_dirty": code_dirty,
        "dataset": dataset,
        "lock": {
            "path": spec.dataset.lock,
            "status": lock.get("status") if lock else None,
            "authorized": bool(lock and lock.get("authorized")),
        },
        "matrix": entries,
        "sft_v2_review": next(
            (
                entry["adapter"]["sft_v2_review"]
                for entry in entries
                if entry.get("adapter") and entry["adapter"].get("required")
            ),
            None,
        ),
        "summary": {
            "runs": len(entries),
            "ready": ready,
            "blocked": blocked,
            "reuse": sum(1 for entry in entries if entry["reuse_path"]),
            "estimated_calls": estimated_calls(spec, matrix),
        },
        "ok": dataset["ok"] and ready > 0,
    }
