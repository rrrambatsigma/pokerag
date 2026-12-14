"""Execution identity, experiment references, and completed-run validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pokerag.bench.manifest import environment, git_state
from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, read_jsonl
from pokerag.experiments.spec import ExperimentSpec, RunPlan
from pokerag.llm.config import load_ladder
from pokerag.llm.execution import GeneratorFactory, build_effective_config
from pokerag.retrieval.config import load_retrieval_config


def index_version(root: Path, strategy: str) -> str | None:
    path = root / "artifacts/indexes" / strategy / "manifest.json"
    if not path.is_file():
        return None
    return read_json(path).get("index_version")


def query_ids(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        ids = [str(row.get("query_id") or row.get("id") or "") for row in rows]
    else:
        ids = [str(row.get("query_id") or row.get("id") or "") for row in read_jsonl(path)]
    ids = [item for item in ids if item]
    if not ids:
        raise ValueError(f"{path}: query ids kosong")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: query id duplikat")
    if path.exists() and path.suffix.lower() == ".jsonl" and path.name.startswith("test-"):
        # Materialized qrels are queried through their paired queries file.
        pass
    return ids


def _dataset_identity(spec: ExperimentSpec) -> dict:
    queries = Path(spec.dataset.queries)
    qrels = Path(spec.dataset.qrels)
    for path in (queries, qrels):
        if not path.is_file():
            raise FileNotFoundError(f"dataset tidak ada: {path}")
    ids = query_ids(queries)
    if spec.limit is not None:
        ids = ids[: spec.limit]
    payload = {
        "name": spec.dataset.name,
        "dataset": spec.dataset.dataset,
        "split": spec.dataset.split,
        "queries": {"path": str(queries), "sha256": sha256_file(queries)},
        "qrels": {"path": str(qrels), "sha256": sha256_file(qrels)},
        "query_ids": ids,
        "query_ids_sha256": sha256_json(ids),
        "limit": spec.limit,
    }
    if spec.dataset.pool_qrels:
        pool = Path(spec.dataset.pool_qrels)
        payload["pool_qrels"] = {
            "path": str(pool),
            "sha256": sha256_file(pool) if pool.is_file() else None,
        }
    if spec.dataset.lock:
        lock = Path(spec.dataset.lock)
        payload["lock"] = {
            "path": str(lock),
            "sha256": sha256_file(lock) if lock.is_file() else None,
        }
    return payload


def _retrieval_effective(spec: ExperimentSpec, plan: RunPlan, root: Path) -> dict:
    cfg = load_retrieval_config(Path(plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml")))
    strategy = str(plan.overrides.get("strategy") or cfg.strategy)
    index_cfg = cfg.index_config()
    mode = str(plan.overrides.get("mode") or "hybrid")
    rerank = bool(plan.overrides.get("rerank", False))
    top_k = int(plan.overrides.get("top_k") or cfg.top_k)
    candidate_k = int(plan.overrides.get("candidate_k") or cfg.top_dense)
    return {
        "kind": "retrieval",
        "variant": plan.variant,
        "strategy": strategy,
        "mode": mode,
        "rerank": rerank,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "index": {
            "snapshot": index_cfg.snapshot,
            "strategy": strategy,
            "index_version": index_version(root, strategy),
            "index_config": str(cfg.index),
        },
        "retrieval_config": {
            "path": str(plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml")),
            "sha256": sha256_file(
                Path(plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml"))
            ),
        },
        "research_protocol": plan.protocol,
    }


def _generation_effective(spec: ExperimentSpec, plan: RunPlan, root: Path) -> tuple[dict, dict]:
    ladder_path = Path(plan.overrides.get("ladder", "configs/ladder.yaml"))
    retrieval_path = Path(plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml"))
    ladder = load_ladder(ladder_path)
    ladder.require_pinned()
    config_root = ladder_path.resolve().parent.parent
    cfg = load_retrieval_config(retrieval_path)
    factory = GeneratorFactory(ladder, config_root)
    seed = int(plan.seed if plan.seed is not None else spec.seeds[0])
    strategy = str(plan.overrides.get("strategy") or ladder.configs[plan.variant].retrieval.strategy)
    overrides = {
        key: value
        for key, value in plan.overrides.items()
        if key not in ("ladder", "retrieval_config", "load_in_4bit", "device", "reranker_device")
    }
    config = build_effective_config(
        ladder=ladder,
        variant_name=plan.variant,
        retrieval=cfg,
        root=config_root,
        prompts=factory.prompt_set(plan.variant),
        seed=seed,
        device=plan.overrides.get("device"),
        load_in_4bit=bool(plan.overrides.get("load_in_4bit", False)),
        overrides=overrides,
        index_version=index_version(root, strategy),
        reranker_device=plan.overrides.get("reranker_device"),
        retrieval_config_path=str(retrieval_path),
        research_protocol=plan.protocol,
    )
    payload = json.loads(config.model_dump_json())
    return payload, {
        "ladder": {"path": str(ladder_path), "sha256": sha256_file(ladder_path)},
        "retrieval_config": {"path": str(retrieval_path), "sha256": sha256_file(retrieval_path)},
    }


def build_execution_identity(
    spec: ExperimentSpec,
    plan: RunPlan,
    *,
    root: str | Path = ".",
) -> dict:
    root = Path(root).resolve()
    code_sha, code_dirty = git_state(root)
    dataset = _dataset_identity(spec)
    if spec.kind == "retrieval":
        effective = _retrieval_effective(spec, plan, root)
        sources = {}
    else:
        effective, sources = _generation_effective(spec, plan, root)
    identity = {
        "code_sha": code_sha,
        "code_dirty": code_dirty,
        "environment": environment(),
        "experiment_kind": spec.kind,
        "stage": spec.stage,
        "execution_protocol": plan.protocol,
        "seed": plan.seed,
        "trace_enabled": plan.trace_enabled,
        "trace_queries": sorted(plan.trace_queries),
        "dataset": dataset,
        "effective_config": effective,
        "effective_config_sha256": sha256_json(effective),
        "sources": sources,
    }
    identity["execution_sha256"] = sha256_json(identity)
    return identity


def experiment_identity(spec: ExperimentSpec, plan: RunPlan, execution_sha256: str) -> dict:
    return {
        "experiment_id": spec.id,
        "condition_id": plan.condition_id,
        "stage": spec.stage,
        "run_key": plan.key,
        "execution_sha256": execution_sha256,
        "experiment_sha256": sha256_json(
            {
                "experiment_id": spec.id,
                "condition_id": plan.condition_id,
                "stage": spec.stage,
                "execution_sha256": execution_sha256,
            }
        ),
    }


def runs_root(root: str | Path = ".") -> Path:
    return Path(root).resolve() / "artifacts/experiments/_runs"


def run_dir(root: str | Path, execution_sha256: str) -> Path:
    return runs_root(root) / execution_sha256


def validate_completed_run(path: str | Path) -> list[str]:
    path = Path(path)
    problems: list[str] = []
    run = path / "run.json"
    manifest = path / "manifest.json"
    if not run.is_file() or not manifest.is_file():
        return [f"missing {item.name}" for item in (run, manifest) if not item.is_file()]
    payload = read_json(run)
    if payload.get("status") != "complete":
        problems.append(f"status bukan complete: {payload.get('status')}")
    identity = payload.get("execution_identity") or {}
    kind = payload.get("kind")
    if kind == "retrieval":
        retrieval = path / "retrieval.json"
        if not retrieval.is_file():
            problems.append("missing retrieval.json")
            return problems
        result = read_json(retrieval)
        expected_ids = identity.get("dataset", {}).get("query_ids") or []
        declared_ids = result.get("meta", {}).get("query_ids")
        observed_ids = [
            str(row.get("query_id") or "")
            for payload_mode in result.get("modes", {}).values()
            for row in payload_mode.get("per_query", [])
        ]
        if declared_ids is not None:
            if declared_ids != expected_ids:
                problems.append("query identity retrieval tidak cocok")
        elif [item for item in observed_ids if item] != expected_ids:
            problems.append("query identity retrieval tidak cocok")
        if any(item not in expected_ids for item in observed_ids if item):
            problems.append("per_query memuat query di luar dataset")
        return problems
    predictions = path / "predictions.jsonl"
    requests = path / "requests.jsonl"
    for item in (predictions, requests):
        if not item.is_file():
            problems.append(f"missing {item.name}")
    if problems:
        return problems
    expected_ids = identity.get("dataset", {}).get("query_ids")
    if not expected_ids:
        problems.append("identity tanpa query_ids")
        return problems
    rows = list(read_jsonl(predictions))
    ids = [str(row.get("query_id") or "") for row in rows]
    if ids != expected_ids:
        problems.append("query identity atau urutan predictions tidak cocok")
    if len(rows) != len(expected_ids):
        problems.append(f"jumlah predictions {len(rows)} != {len(expected_ids)}")
    if len(set(ids)) != len(ids):
        problems.append("query_id duplikat di predictions")
    qrels_sha = identity.get("dataset", {}).get("qrels", {}).get("sha256")
    manifest_payload = read_json(manifest)
    if qrels_sha and manifest_payload.get("qrels_sha256") not in (None, qrels_sha):
        problems.append("qrels hash di manifest tidak cocok")
    effective = identity.get("effective_config")
    if effective is not None:
        if manifest_payload.get("extra", {}).get("effective") != effective:
            # Retrieval runs do not write a generation manifest in the same shape.
            if identity.get("experiment_kind") == "generation":
                problems.append("effective config tidak cocok")
    return problems


def find_execution(root: str | Path, execution_sha256: str) -> Path | None:
    path = run_dir(root, execution_sha256)
    if path.is_dir() and not validate_completed_run(path):
        return path
    return None
