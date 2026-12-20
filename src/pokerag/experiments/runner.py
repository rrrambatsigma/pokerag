"""Execute an experiment matrix through the existing PokeRAG pipeline."""

from __future__ import annotations

from tqdm.auto import tqdm

import json
import os
import shutil
from pathlib import Path
from typing import Any

from pokerag.bench.manifest import write_jsonl
from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, write_json, write_jsonl as write_jsonl_rows
from pokerag.eval.metrics import evaluate_gold
from pokerag.eval.qrels import load_gold, load_queries
from pokerag.experiments.guard import is_locked
from pokerag.experiments.identity import resolve
from pokerag.experiments.identity import (
    build_execution_identity,
    experiment_identity,
    find_execution,
    run_dir,
    validate_completed_run,
)
from pokerag.experiments.preflight import preflight
from pokerag.experiments.spec import ExperimentSpec, RunPlan, expand
from pokerag.llm.config import load_ladder
from pokerag.llm.runner import run_variant
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.eval import evaluate as evaluate_legacy
from pokerag.retrieval.eval import load_qrels
from pokerag.retrieval.pipeline import Retriever
from pokerag.retrieval.rerank import CrossEncoderReranker


def _experiment_dir(root: Path, spec: ExperimentSpec) -> Path:
    return root / spec.output_root / spec.id


def _preserve(path: Path) -> None:
    if not path.is_file():
        return
    digest = sha256_file(path)[:12]
    history = path.parent / "history"
    history.mkdir(parents=True, exist_ok=True)
    target = history / f"{path.stem}-{digest}{path.suffix}"
    if not target.exists():
        shutil.copy2(path, target)


def _write_sidecar(path: Path, identity: dict, kind: str, artifacts: dict, status: str = "complete") -> None:
    write_json(
        path / "run.json",
        {
            "format": "pokerag-execution-run-v1",
            "status": status,
            "kind": kind,
            "execution_sha256": identity["execution_sha256"],
            "execution_identity": identity,
            "artifacts": artifacts,
            "hashes": {
                name: sha256_file(path / filename)
                for name, filename in artifacts.items()
                if (path / filename).is_file()
            },
        },
    )


def _run_variant(spec: ExperimentSpec, plan: RunPlan, identity: dict, root: Path) -> Path:
    ladder_path = resolve(root, plan.overrides.get("ladder", "configs/ladder.yaml"))
    retrieval_path = resolve(root, plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml"))
    ladder = load_ladder(ladder_path)
    if plan.seed not in ladder.sampling.seeds:
        raise ValueError(f"seed {plan.seed} tidak ada di ladder {ladder.sampling.seeds}")
    run_index = ladder.sampling.seeds.index(int(plan.seed))
    staging = root / "artifacts/experiments/_staging" / f"{identity['execution_sha256']}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        returned = run_variant(
            ladder_path=ladder_path,
            variant_name=plan.variant,
            queries_path=resolve(root, spec.dataset.queries),
            run_index=run_index,
            limit=plan.limit,
            out_root=staging,
            retrieval_config=retrieval_path,
            mode=plan.overrides.get("mode"),
            rerank=plan.overrides.get("rerank"),
            planner=plan.overrides.get("planner"),
            verifier=plan.overrides.get("verifier"),
            sufficiency=plan.overrides.get("sufficiency"),
            retry=plan.overrides.get("retry"),
            sufficiency_threshold=plan.overrides.get("sufficiency_threshold"),
            load_in_4bit=bool(plan.overrides.get("load_in_4bit", False)),
            reranker_device=plan.overrides.get("reranker_device"),
            device=plan.overrides.get("device"),
            trace_enabled=plan.trace_enabled,
            strategy=plan.overrides.get("strategy"),
            top_k=plan.overrides.get("top_k"),
            candidate_k=plan.overrides.get("candidate_k"),
            tools=plan.overrides.get("tools"),
            research_protocol=plan.protocol,
            no_overwrite=True,
            progress=True,
        )
        final = run_dir(root, identity["execution_sha256"])
        if final.exists():
            raise FileExistsError(f"execution dir sudah ada: {final}")
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(returned, final)
        artifacts = {
            "manifest": "manifest.json",
            "predictions": "predictions.jsonl",
            "requests": "requests.jsonl",
            "evidence": "evidence.jsonl",
        }
        if (final / "traces.jsonl").is_file():
            artifacts["traces"] = "traces.jsonl"
        _write_sidecar(final, identity, "generation", artifacts)
        return final
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _run_retrieval(spec: ExperimentSpec, plan: RunPlan, identity: dict, root: Path) -> Path:
    retrieval_path = resolve(root, plan.overrides.get("retrieval_config", "configs/retrieval.v2.yaml"))
    cfg = load_retrieval_config(retrieval_path)
    strategy = str(plan.overrides.get("strategy") or cfg.strategy)
    mode = str(plan.overrides.get("mode") or "hybrid")
    candidate_k = int(plan.overrides.get("candidate_k") or cfg.top_dense)
    ks = [int(value) for value in plan.overrides.get("ks", [5, 10])]
    rerank_enabled = bool(plan.overrides.get("rerank", False))
    reranker = None
    reranker_info = None
    if rerank_enabled:
        ladder = load_ladder(resolve(root, plan.overrides.get("ladder", "configs/ladder.yaml")))
        if ladder.reranker is None:
            raise ValueError("rerank diminta tetapi ladder tidak punya reranker")
        device = str(plan.overrides.get("reranker_device") or "cpu")
        reranker = CrossEncoderReranker(ladder.reranker, device=device)
        reranker_info = {
            "model_id": ladder.reranker.model_id,
            "revision": ladder.reranker.revision,
            "device": device,
        }

    qrels_path = resolve(root, spec.dataset.qrels)
    first = next(iter(qrels_path.read_text(encoding="utf-8").splitlines()), "")
    is_gold = '"gold"' in first
    if is_gold:
        golds = sorted(load_gold(qrels_path), key=lambda gold: gold.query_id)
        if plan.limit is not None:
            golds = golds[: plan.limit]
        with Retriever(cfg, strategy=strategy) as retriever:
            result = evaluate_gold(
                retriever,
                golds,
                modes=[mode],
                ks=ks,
                rerank=reranker.rerank if reranker is not None else None,
                rerank_candidates=candidate_k if reranker is not None else None,
                candidate_k=candidate_k,
                progress=True,
            )
            index_version = retriever.index_version
    else:
        qrels = sorted(load_qrels(qrels_path), key=lambda qrel: qrel.query_id)
        if plan.limit is not None:
            qrels = qrels[: plan.limit]
        with Retriever(cfg, strategy=strategy) as retriever:
            result = evaluate_legacy(
                retriever,
                qrels,
                modes=[mode],
                ks=ks,
                rerank=reranker.rerank if reranker is not None else None,
                rerank_candidates=candidate_k,
                top_k=candidate_k,
                progress=True,
            )
            index_version = retriever.index_version
    result["meta"] = {
        "queries": spec.dataset.queries,
        "qrels": spec.dataset.qrels,
        "strategy": strategy,
        "mode": mode,
        "candidate_k": candidate_k,
        "ks": ks,
        "rerank": reranker_info,
        "index_version": index_version,
        "dataset": spec.dataset.dataset,
        "split": spec.dataset.split,
        "execution_sha256": identity["execution_sha256"],
        "query_ids": identity.get("dataset", {}).get("query_ids", []),
        "evaluator": "gold" if is_gold else "legacy",
    }
    final = run_dir(root, identity["execution_sha256"])
    if final.exists():
        raise FileExistsError(f"execution dir sudah ada: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    final.mkdir(parents=True)
    write_json(
        final / "manifest.json",
        {
            "format": "pokerag-retrieval-run-v1",
            **result["meta"],
            "identity": identity,
            "effective_config": identity.get("effective_config"),
        },
    )
    write_json(final / "retrieval.json", result)
    per_query = []
    for mode_name, payload in result.get("modes", {}).items():
        for row in payload.get("per_query", []):
            per_query.append({"mode": mode_name, **row})
    write_jsonl_rows(final / "per_query.jsonl", per_query)
    _write_sidecar(
        final,
        identity,
        "retrieval",
        {
            "manifest": "manifest.json",
            "retrieval": "retrieval.json",
            "per_query": "per_query.jsonl",
        },
    )
    return final


def run_experiment(
    spec: ExperimentSpec,
    *,
    root: str | Path = ".",
    stage: str | None = None,
    include_provisional: bool = False,
    fail_fast: bool = False,
    authorization_tokens: list[str] | None = None,
) -> dict:
    root = Path(root).resolve()
    stage = stage or spec.stage
    report = preflight(
        spec,
        root=root,
        stage=stage,
        include_provisional=include_provisional,
        authorization_tokens=authorization_tokens,
    )
    if not report["dataset"]["ok"]:
        if is_locked(spec, root):
            raise PermissionError("locked dataset belum diotorisasi atau tidak valid; lihat preflight")
        raise RuntimeError("dataset preflight gagal; lihat report")
    if is_locked(spec, root):
        if not report["ok"]:
            raise PermissionError("locked dataset belum diotorisasi atau tidak valid; lihat preflight")
    elif stage == "final" and not report["ok"]:
        raise RuntimeError("final preflight gagal; lihat report")
    exp_dir = _experiment_dir(root, spec)
    exp_dir.mkdir(parents=True, exist_ok=True)
    for name in ("preflight.json", "matrix.json", "refs.jsonl", "result.json"):
        _preserve(exp_dir / name)
    write_json(exp_dir / "preflight.json", report)
    write_json(exp_dir / "matrix.json", report)
    refs: list[dict] = []
    with tqdm(total=len(report["matrix"]), desc=spec.id, unit="run", position=0) as bar:
        for entry in report["matrix"]:
            bar.set_description(entry["key"])
            plan = next(item for item in expand(spec) if item.key == entry["key"])
            if not entry["ready"]:
                refs.append({**entry, "outcome": "skipped"})
                write_jsonl_rows(exp_dir / "refs.jsonl", refs)
                bar.update(1)
                bar.set_postfix_str(refs[-1]["outcome"])
                if fail_fast:
                    break
                continue
            execution_sha = entry["execution_sha256"]
            existing = find_execution(root, execution_sha)
            if existing:
                refs.append({**entry, "outcome": "reused", "path": str(existing)})
                write_jsonl_rows(exp_dir / "refs.jsonl", refs)
                bar.update(1)
                bar.set_postfix_str("reused")
                continue
            try:
                if spec.kind == "retrieval":
                    final = _run_retrieval(spec, plan, build_execution_identity(spec, plan, root=root), root)
                else:
                    final = _run_variant(spec, plan, build_execution_identity(spec, plan, root=root), root)
                refs.append({**entry, "outcome": "executed", "path": str(final)})
                write_jsonl_rows(exp_dir / "refs.jsonl", refs)
                bar.update(1)
                bar.set_postfix_str("executed")
            except Exception as error:
                refs.append({**entry, "outcome": "failed", "error": str(error)})
                write_jsonl_rows(exp_dir / "refs.jsonl", refs)
                bar.update(1)
                bar.set_postfix_str(refs[-1]["outcome"])
                if fail_fast:
                    break
    write_jsonl_rows(exp_dir / "refs.jsonl", refs)
    write_json(
        exp_dir / "result.json",
        {
            "format": "pokerag-experiment-result-v1",
            "experiment_id": spec.id,
            "stage": stage,
            "runs": len(refs),
            "executed": sum(1 for ref in refs if ref["outcome"] == "executed"),
            "reused": sum(1 for ref in refs if ref["outcome"] == "reused"),
            "skipped": sum(1 for ref in refs if ref["outcome"] == "skipped"),
            "failed": sum(1 for ref in refs if ref["outcome"] == "failed"),
            "refs": refs,
        },
    )
    return {"experiment_dir": str(exp_dir), "result": read_json(exp_dir / "result.json")}
