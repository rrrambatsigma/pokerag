"""Read-only preflight checks for an experiment matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pokerag.bench.manifest import git_state
from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, read_jsonl
from pokerag.eval.qrels import load_gold
from pokerag.experiments.identity import (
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
    queries = Path(spec.dataset.queries)
    qrels = Path(spec.dataset.qrels)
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
        lock = Path(spec.dataset.lock)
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
    }


def preflight(
    spec: ExperimentSpec,
    *,
    root: str | Path = ".",
    stage: str | None = None,
    include_provisional: bool = False,
) -> dict:
    root = Path(root).resolve()
    stage = stage or spec.stage
    matrix = expand(spec)
    dataset = _dataset_checks(spec, root)
    code_sha, code_dirty = git_state(root)
    lock = None
    if spec.dataset.lock and Path(spec.dataset.lock).is_file():
        lock = read_json(Path(spec.dataset.lock))
    if stage == "final":
        if not lock:
            dataset["problems"].append("final membutuhkan lock manifest")
        else:
            if lock.get("status") != "locked" or not lock.get("authorized"):
                dataset["problems"].append("lock belum locked/authorized")
        if code_dirty:
            dataset["problems"].append("final membutuhkan working tree bersih")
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
        try:
            identity = build_execution_identity(spec, plan, root=root)
            execution_sha = identity["execution_sha256"]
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
                "ready": status == "active" and not reasons,
                "reasons": reasons,
            }
        )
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
            "authorized": lock.get("authorized") if lock else None,
        },
        "matrix": entries,
        "summary": {
            "runs": len(entries),
            "ready": ready,
            "blocked": blocked,
            "reuse": sum(1 for entry in entries if entry["reuse_path"]),
            "estimated_calls": estimated_calls(spec, matrix),
        },
        "ok": dataset["ok"] and ready > 0,
    }
