"""Rescore stored retrieval rankings against another qrels version."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import read_json, write_json
from pokerag.eval.metrics import METRIC_VERSION, evaluate_gold
from pokerag.eval.qrels import load_gold
from pokerag.experiments.identity import validate_completed_run
from pokerag.retrieval.types import Hit


class StoredRankings:
    def __init__(self, rankings: dict[str, list[Hit]]) -> None:
        self.rankings = rankings

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5) -> list[Hit]:
        return list(self.rankings.get(query, [])[:top_k])


def _load_rankings(run: Path) -> tuple[dict[str, list[Hit]], dict]:
    payload = read_json(run / "run.json")
    if payload.get("kind") != "retrieval":
        raise ValueError(f"{run}: bukan retrieval run")
    result = read_json(run / "retrieval.json")
    rankings: dict[str, list[Hit]] = {}
    mode = ""
    for mode_name, block in (result.get("modes") or {}).items():
        mode = mode_name
        for row in block.get("per_query", []):
            query_id = str(row.get("query_id"))
            rankings[query_id] = [
                Hit(
                    chunk_id=str(item["chunk_id"]),
                    score=float(item.get("score", 0.0)),
                    rank=int(item.get("rank", index + 1)),
                    source=str(item.get("source") or mode_name),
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
    return rankings, {"mode": mode, "meta": result.get("meta") or {}}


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
    rankings, info = _load_rankings(run)
    golds = sorted(load_gold(Path(qrels)), key=lambda gold: gold.query_id)
    query_to_text = {gold.query_id: gold.query for gold in golds}
    # StoredRankings is keyed by query id; evaluate_gold calls search with the
    # query text, so wrap the lookup with the identity map.
    by_text = {
        query_to_text[query_id]: hits
        for query_id, hits in rankings.items()
        if query_id in query_to_text
    }
    result = evaluate_gold(
        StoredRankings(by_text),
        golds,
        modes=[info["mode"] or "stored"],
        ks=[int(value) for value in ks],
        candidate_k=max(int(value) for value in ks),
    )
    qrels_hash = sha256_file(Path(qrels))
    evaluation_identity = {
        "run_execution_sha256": read_json(run / "run.json").get("execution_sha256"),
        "qrels_sha256": qrels_hash,
        "metric_version": METRIC_VERSION,
        "cutoffs": sorted({int(value) for value in ks}),
    }
    payload = {
        "format": "pokerag-rescore-v1",
        "run": str(run),
        "qrels": str(qrels),
        "qrels_sha256": qrels_hash,
        "evaluation_identity": evaluation_identity,
        "evaluation_sha256": sha256_json(evaluation_identity),
        "result": result,
    }
    if output:
        write_json(Path(output), payload)
    return payload
