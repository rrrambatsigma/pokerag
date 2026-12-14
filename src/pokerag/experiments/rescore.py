"""Rescore stored retrieval rankings against another qrels version."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, write_json
from pokerag.eval.metrics import METRIC_VERSION, evaluate_ranked
from pokerag.eval.qrels import load_gold
from pokerag.experiments.identity import validate_completed_run
from pokerag.retrieval.types import Hit


def _load_rankings(run: Path) -> tuple[dict[str, list[Hit]], dict[str, str], dict]:
    payload = read_json(run / "run.json")
    if payload.get("kind") != "retrieval":
        raise ValueError(f"{run}: bukan retrieval run")
    result = read_json(run / "retrieval.json")
    meta = result.get("meta") or {}
    modes = result.get("modes") or {}
    populated = [name for name, block in modes.items() if block.get("per_query")]
    if len(populated) != 1:
        raise ValueError(
            f"{run}: rescoring membutuhkan tepat satu mode dengan ranking, "
            f"ditemukan {populated}"
        )
    mode = populated[0]
    rankings: dict[str, list[Hit]] = {}
    queries: dict[str, str] = {}
    for row in modes[mode].get("per_query", []):
        query_id = str(row.get("query_id"))
        if "top_hits" not in row:
            raise ValueError(f"{run}: {query_id} tidak punya top_hits; ranking tidak lengkap")
        queries[query_id] = str(row.get("query") or "")
        rankings[query_id] = [
            Hit(
                chunk_id=str(item["chunk_id"]),
                score=float(item.get("score", 0.0)),
                rank=int(item.get("rank", index + 1)),
                source=str(item.get("source") or mode),
                doc_id=str(item["doc_id"]),
                text="",
                heading_path=[],
                char_start=int(item.get("char_start", 0)),
                char_end=int(item.get("char_end", 0)),
                url="",
            )
            for index, item in enumerate(row.get("top_hits") or [])
        ]
    if not rankings:
        raise ValueError(f"{run}: tidak ada stored rankings")
    return rankings, queries, {"mode": mode, "meta": meta, "result": result}


def _validate_query_identity(
    run: Path,
    rankings: dict[str, list[Hit]],
    queries: dict[str, str],
    golds: Sequence,
) -> list[str]:
    """Reject rescoring when stored rankings belong to different queries."""
    problems: list[str] = []
    gold_by_id = {gold.query_id: gold for gold in golds}
    unknown = sorted(set(rankings) - set(gold_by_id))
    if unknown:
        problems.append(f"ranking untuk query di luar qrels: {unknown[:5]}")
    for query_id, gold in gold_by_id.items():
        if query_id not in queries:
            continue
        stored = " ".join(queries[query_id].split())
        expected = " ".join(gold.query.split())
        if stored and stored != expected:
            problems.append(f"query text tidak cocok untuk {query_id}")
    if problems:
        raise ValueError(f"{run}: query identity tidak valid: {problems}")
    return problems


def rescore(
    run: str | Path,
    *,
    qrels: str | Path,
    ks: Sequence[int] = (5, 10),
    output: str | Path | None = None,
) -> dict:
    run = Path(run)
    problems = validate_completed_run(run)
    if problems:
        raise ValueError(f"{run}: completed run tidak valid: {problems}")
    rankings, queries, info = _load_rankings(run)
    meta = info["meta"]
    supported_depth = meta.get("candidate_k")
    if supported_depth is None:
        candidates = meta.get("ks") or []
        supported_depth = max((int(value) for value in candidates), default=None)
    if supported_depth is None:
        raise ValueError(f"{run}: metadata depth tidak tersedia; rescoring ditolak")
    cutoffs = sorted({int(value) for value in ks})
    if not cutoffs or cutoffs[0] < 1:
        raise ValueError("ks tidak valid")
    if cutoffs[-1] > int(supported_depth):
        raise ValueError(
            f"cutoff {cutoffs[-1]} melebihi stored depth {supported_depth}; "
            "ranking tidak mendukung cutoff tersebut"
        )
    golds = sorted(load_gold(Path(qrels)), key=lambda gold: gold.query_id)
    _validate_query_identity(run, rankings, queries, golds)
    result = evaluate_ranked(
        rankings,
        golds,
        modes=[info["mode"]],
        ks=cutoffs,
    )
    qrels_hash = sha256_file(Path(qrels))
    evaluation_identity = {
        "run_execution_sha256": read_json(run / "run.json").get("execution_sha256"),
        "qrels_sha256": qrels_hash,
        "metric_version": METRIC_VERSION,
        "cutoffs": cutoffs,
    }
    payload = {
        "format": "pokerag-rescore-v1",
        "run": str(run),
        "qrels": str(qrels),
        "qrels_sha256": qrels_hash,
        "supported_depth": int(supported_depth),
        "evaluation_identity": evaluation_identity,
        "evaluation_sha256": sha256_json({"identity": evaluation_identity, "result": result}),
        "result": result,
    }
    if output:
        write_json(Path(output), payload)
    return payload
