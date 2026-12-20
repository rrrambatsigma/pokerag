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


GENERATION_OVERRIDES = {
    "mode", "rerank", "planner", "verifier", "sufficiency", "retry",
    "sufficiency_threshold", "strategy", "top_k", "candidate_k", "tools",
    "ladder", "retrieval_config", "load_in_4bit", "device", "reranker_device",
}
RETRIEVAL_OVERRIDES = {
    "strategy", "mode", "rerank", "candidate_k", "ks", "reranker_device",
    "ladder", "retrieval_config",
}


def validate_overrides(kind: str, overrides: dict) -> None:
    allowed = GENERATION_OVERRIDES if kind in ("generation", "tool") else RETRIEVAL_OVERRIDES
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"override tidak didukung untuk {kind}: {unknown}")


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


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
    if any(not item for item in ids):
        raise ValueError(f"{path}: ada query id kosong")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: query id duplikat")
    if not ids:
        raise ValueError(f"{path}: query ids kosong")
    return sorted(ids)


def _dataset_identity(spec: ExperimentSpec, root: Path) -> dict:
    queries = resolve(root, spec.dataset.queries)
    qrels = resolve(root, spec.dataset.qrels)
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
    if spec.dataset.lock:
        lock = resolve(root, spec.dataset.lock)
        payload["lock"] = {
            "path": str(lock),
            "sha256": sha256_file(lock) if lock.is_file() else None,
        }
    return payload


def _retrieval_effective(spec: ExperimentSpec, plan: RunPlan, root: Path) -> dict:
    validate_overrides("retrieval", plan.overrides)
    retrieval_path = resolve(root, plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml"))
    cfg = load_retrieval_config(retrieval_path)
    strategy = str(plan.overrides.get("strategy") or cfg.strategy)
    index_cfg = cfg.index_config()
    mode = str(plan.overrides.get("mode") or "hybrid")
    rerank = bool(plan.overrides.get("rerank", False))
    candidate_k = int(plan.overrides.get("candidate_k") or cfg.top_dense)
    ks = [int(value) for value in plan.overrides.get("ks", [5, 10])]
    if sorted(set(ks)) != ks or not ks or ks[0] < 1:
        raise ValueError("ks harus unik, terurut, dan >= 1")
    reranker = None
    if rerank:
        ladder_path = resolve(root, plan.overrides.get("ladder", "configs/ladder.yaml"))
        ladder = load_ladder(ladder_path)
        if ladder.reranker is None:
            raise ValueError("rerank diminta tetapi ladder tidak punya reranker")
        device = str(plan.overrides.get("reranker_device") or ladder.reranker.device)
        reranker = {
            "model_id": ladder.reranker.model_id,
            "revision": ladder.reranker.revision,
            "dtype": "float32" if device.startswith("cpu") else ladder.reranker.dtype,
            "device": device,
            "candidates": candidate_k,
        }
    return {
        "kind": "retrieval",
        "variant": plan.variant,
        "strategy": strategy,
        "mode": mode,
        "rerank": rerank,
        "candidate_k": candidate_k,
        "cutoffs": ks,
        "source_depth": {"dense": cfg.top_dense, "bm25": cfg.top_bm25},
        "reranker": reranker,
        "index": {
            "snapshot": index_cfg.snapshot,
            "strategy": strategy,
            "index_version": index_version(root, strategy),
            "index_config": str(cfg.index),
            "index_config_sha256": sha256_file(resolve(root, str(cfg.index))),
        },
        "retrieval_config": {
            "path": str(retrieval_path),
            "sha256": sha256_file(retrieval_path),
        },
        "metric_version": "v2",
        "research_protocol": plan.protocol,
    }


def _generation_effective(spec: ExperimentSpec, plan: RunPlan, root: Path) -> tuple[dict, dict]:
    validate_overrides(spec.kind, plan.overrides)
    ladder_path = resolve(root, plan.overrides.get("ladder", "configs/ladder.yaml"))
    retrieval_path = resolve(root, plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml"))
    ladder = load_ladder(ladder_path)
    ladder.require_pinned()
    if ladder.verifier is not None and ladder.verifier.remote is not None:
        from pokerag.experiments.guard import is_locked
        if spec.stage != "dev" or is_locked(spec, root):
            raise PermissionError("Remote verifier pilot is restricted to unlocked dev experiments")
    config_root = ladder_path.resolve().parent.parent
    cfg = load_retrieval_config(retrieval_path)
    factory = GeneratorFactory(ladder, config_root)
    seed = int(plan.seed if plan.seed is not None else spec.seeds[0])
    strategy = str(plan.overrides.get("strategy") or ladder.configs[plan.variant].retrieval.strategy)
    effective_mode = str(plan.overrides.get("mode") or ladder.configs[plan.variant].retrieval.mode)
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
        index_version=None if effective_mode == "off" else index_version(root, strategy),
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
    dataset = _dataset_identity(spec, root)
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


def _retrieval_eligibility(qrels_path: Path) -> tuple[list[str], list[str]]:
    from pokerag.eval.qrels import load_gold
    from pokerag.retrieval.eval import load_qrels

    first = next(iter(read_jsonl(qrels_path)), None)
    if first is None:
        raise ValueError(f"{qrels_path}: qrels kosong")
    if "gold" in first:
        golds = load_gold(qrels_path)
        eligible = [gold.query_id for gold in golds if gold.answerable and gold.gold]
        skipped = [gold.query_id for gold in golds if gold.answerable and not gold.gold]
        return sorted(eligible), sorted(skipped)
    qrels = load_qrels(qrels_path)
    return sorted(qrel.query_id for qrel in qrels), []


def validate_completed_run(
    path: str | Path,
    expected_execution_sha256: str | None = None,
) -> list[str]:
    path = Path(path)
    problems: list[str] = []
    run = path / "run.json"
    manifest = path / "manifest.json"
    if not run.is_file() or not manifest.is_file():
        return [f"missing {item.name}" for item in (run, manifest) if not item.is_file()]
    payload = read_json(run)
    execution_sha = expected_execution_sha256 or path.name
    identity = payload.get("execution_identity") or {}
    declared_sha = payload.get("execution_sha256")
    if declared_sha != execution_sha:
        problems.append("execution_sha256 sidecar tidak cocok dengan directory/expected")
    if identity.get("execution_sha256") != declared_sha:
        problems.append("execution_sha256 di identity tidak cocok")
    content = {key: value for key, value in identity.items() if key != "execution_sha256"}
    if content and sha256_json(content) != declared_sha:
        problems.append("identity content hash tidak cocok")
    if payload.get("status") != "complete":
        problems.append(f"status bukan complete: {payload.get('status')}")
    artifacts = payload.get("artifacts") or {}
    hashes = payload.get("hashes") or {}
    for logical, filename in artifacts.items():
        item = path / filename
        if not item.is_file():
            problems.append(f"artifact {logical} tidak ada: {filename}")
            continue
        declared = hashes.get(logical)
        actual = sha256_file(item)
        if declared != actual:
            problems.append(f"artifact hash {logical} tidak cocok")
    kind = payload.get("kind")
    expected_ids = identity.get("dataset", {}).get("query_ids") or []
    if not expected_ids:
        problems.append("identity tanpa query_ids")
        return problems
    if kind == "retrieval":
        for logical in ("manifest", "retrieval", "per_query"):
            if logical not in artifacts:
                problems.append(f"artifact wajib tidak dideklarasikan: {logical}")
        retrieval = path / artifacts.get("retrieval", "retrieval.json")
        if not retrieval.is_file():
            return problems
        result = read_json(retrieval)
        declared_ids = result.get("meta", {}).get("query_ids")
        if declared_ids != expected_ids:
            problems.append("query identity retrieval tidak cocok")
        qrels_path = identity.get("dataset", {}).get("qrels", {}).get("path")
        if not qrels_path:
            problems.append("identity retrieval tanpa qrels")
            return problems
        evaluator = result.get("meta", {}).get("evaluator")
        if evaluator == "legacy":
            eligible = sorted(expected_ids)
            skipped = []
        else:
            eligible, skipped = _retrieval_eligibility(Path(qrels_path))
        if evaluator != "legacy" and result.get("usable") != len(eligible):
            problems.append(f"usable retrieval {result.get('usable')} != {len(eligible)}")
        if evaluator != "legacy" and result.get("skipped") != len(skipped):
            problems.append(f"skipped retrieval {result.get('skipped')} != {len(skipped)}")
        observed: list[str] = []
        for mode, block in (result.get("modes") or {}).items():
            if not isinstance(block, dict):
                problems.append(f"mode retrieval tidak valid: {mode}")
                continue
            for row in block.get("per_query", []):
                observed.append(str(row.get("query_id") or ""))
                if "top_hits" not in row:
                    problems.append(f"top_hits tidak tercatat: {row.get('query_id')}")
        if observed != eligible:
            problems.append("per_query retrieval tidak cocok dengan query eligible")
        manifest_payload = read_json(manifest)
        if manifest_payload.get("effective_config") != identity.get("effective_config"):
            problems.append("effective config retrieval tidak cocok")
        return problems
    for logical in ("manifest", "predictions", "requests", "evidence"):
        if logical not in artifacts:
            problems.append(f"artifact wajib tidak dideklarasikan: {logical}")
    predictions = path / artifacts.get("predictions", "predictions.jsonl")
    requests = path / artifacts.get("requests", "requests.jsonl")
    evidence = path / artifacts.get("evidence", "evidence.jsonl")
    for item in (predictions, requests, evidence):
        if not item.is_file():
            problems.append(f"missing {item.name}")
    if problems:
        return problems
    prediction_rows = list(read_jsonl(predictions))
    prediction_ids = [str(row.get("query_id") or "") for row in prediction_rows]
    if prediction_ids != expected_ids:
        problems.append("query identity atau urutan predictions tidak cocok")
    if len(prediction_ids) != len(set(prediction_ids)):
        problems.append("query_id duplikat di predictions")
    request_rows = list(read_jsonl(requests))
    request_ids = [str(row.get("query_id") or "") for row in request_rows]
    if request_ids != expected_ids:
        problems.append("query identity atau urutan requests tidak cocok")
    evidence_rows = list(read_jsonl(evidence))
    evidence_ids = [str(row.get("query_id") or "") for row in evidence_rows]
    if evidence_ids != expected_ids:
        problems.append("query identity atau urutan evidence tidak cocok")
    effective = identity.get("effective_config") or {}
    corpus = effective.get("corpus") or {}
    modes = effective.get("retrieval", {}).get("mode")
    for row in evidence_rows:
        if row.get("retrieval_status") not in ("retrieved", "skipped"):
            problems.append(f"evidence status tidak valid: {row.get('query_id')}")
        if modes == "off" and (row.get("retrieval_status") != "skipped" or row.get("final_evidence")):
            problems.append(f"evidence B0/B1 harus skipped: {row.get('query_id')}")
        if corpus.get("snapshot") and row.get("snapshot") != corpus.get("snapshot"):
            problems.append(f"evidence snapshot tidak cocok: {row.get('query_id')}")
        if corpus.get("index_version") and row.get("index_version") != corpus.get("index_version"):
            problems.append(f"evidence index_version tidak cocok: {row.get('query_id')}")
    manifest_payload = read_json(manifest)
    if manifest_payload.get("extra", {}).get("effective") != effective:
        problems.append("effective config generation tidak cocok")
    qrels_sha = identity.get("dataset", {}).get("qrels", {}).get("sha256")
    if qrels_sha and manifest_payload.get("qrels_sha256") not in (None, qrels_sha):
        problems.append("qrels hash di manifest tidak cocok")
    if identity.get("trace_enabled"):
        if "traces" not in artifacts:
            problems.append("trace enabled tetapi artifact traces tidak dideklarasikan")
        else:
            trace_path = path / artifacts["traces"]
            if not trace_path.is_file():
                problems.append("trace file tidak ada")
            else:
                trace_rows = list(read_jsonl(trace_path))
                trace_ids = [str(row.get("query_id") or "") for row in trace_rows]
                if trace_ids != expected_ids:
                    problems.append("trace query identity tidak cocok")
    return problems


def find_execution(root: str | Path, execution_sha256: str) -> Path | None:
    path = run_dir(root, execution_sha256)
    if path.is_dir() and not validate_completed_run(path):
        return path
    return None
