from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerag.core.hashing import sha256_file, sha256_json
from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold
from pokerag.experiments.identity import build_execution_identity, run_dir
from pokerag.experiments.rescore import rescore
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


def make_run(root: Path) -> tuple[Path, Path, Path]:
    prepare_root(root)
    queries = root / "queries.jsonl"
    qrels = root / "qrels.jsonl"
    pool = root / "pool.jsonl"
    write_jsonl(queries, [{"query_id": "q1", "text": "one"}])
    write_gold(qrels, [GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d1", (GoldSpan(0, 10),)),), ("A",))])
    write_gold(pool, [GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d2", (GoldSpan(0, 10),)),), ("A",))])
    spec = ExperimentSpec(
        id="rescore",
        title="rescore",
        kind="retrieval",
        stage="dev",
        dataset=DatasetSpec(name="dev", dataset="dev", split="dev", queries=str(queries), qrels=str(qrels)),
        conditions=[ConditionSpec(id="hybrid", variant="B3", overrides={"mode": "hybrid", "retrieval_config": "configs/retrieval.qdrant.yaml"})],
        seeds=[7],
    )
    identity = build_execution_identity(spec, expand(spec)[0], root=root)
    path = run_dir(root, identity["execution_sha256"])
    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"effective_config": identity["effective_config"]})
    write_json(path / "retrieval.json", {
        "meta": {"query_ids": ["q1"], "evaluator": "gold", "mode": "hybrid", "candidate_k": 20, "ks": [5, 10]},
        "usable": 1,
        "skipped": 0,
        "modes": {"hybrid": {"per_query": [{
            "query_id": "q1",
            "query": "one",
            "top_hits": [{"chunk_id": "c1", "doc_id": "d1", "char_start": 0, "char_end": 10, "score": 1.0, "rank": 1, "source": "hybrid"}],
        }]}},
    })
    write_jsonl(path / "per_query.jsonl", [])
    artifacts = {"manifest": "manifest.json", "retrieval": "retrieval.json", "per_query": "per_query.jsonl"}
    write_json(path / "run.json", {
        "status": "complete",
        "kind": "retrieval",
        "execution_sha256": identity["execution_sha256"],
        "execution_identity": identity,
        "artifacts": artifacts,
        "hashes": {key: sha256_file(path / filename) for key, filename in artifacts.items()},
    })
    return path, qrels, pool


def test_rescore_pool_and_augmented_without_retrieval_call(tmp_path: Path) -> None:
    path, qrels, pool = make_run(tmp_path)
    pool_result = rescore(path, qrels=pool, ks=[5], output=tmp_path / "rescore-pool.json")
    augmented = rescore(path, qrels=qrels, ks=[5], output=tmp_path / "rescore-augmented.json")
    assert pool_result["result"]["usable"] == 1
    assert pool_result["result"]["modes"]["hybrid"]["summary"]["doc_recall@5"] == 0.0
    assert augmented["result"]["modes"]["hybrid"]["summary"]["doc_recall@5"] == 1.0
    assert pool_result["qrels_sha256"] == sha256_file(pool)
    assert (tmp_path / "rescore-pool.json").is_file()


def _rewrite_retrieval(path: Path, payload: dict) -> None:
    write_json(path / "retrieval.json", payload)
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    run["hashes"]["retrieval"] = sha256_file(path / "retrieval.json")
    write_json(path / "run.json", run)


def test_observed_empty_ranking_is_a_valid_result(tmp_path: Path) -> None:
    path, qrels, _ = make_run(tmp_path)
    payload = json.loads((path / "retrieval.json").read_text(encoding="utf-8"))
    payload["modes"]["hybrid"]["per_query"][0]["top_hits"] = []
    _rewrite_retrieval(path, payload)
    result = rescore(path, qrels=qrels, ks=[5])
    assert result["result"]["usable"] == 1
    assert result["result"]["missing_queries"] == []
    assert result["result"]["modes"]["hybrid"]["summary"]["doc_recall@5"] == 0.0


def test_missing_ranking_is_rejected_not_scored_as_zero(tmp_path: Path) -> None:
    path, qrels, _ = make_run(tmp_path)
    payload = json.loads((path / "retrieval.json").read_text(encoding="utf-8"))
    payload["modes"]["hybrid"]["per_query"] = []
    _rewrite_retrieval(path, payload)
    with pytest.raises(ValueError, match="tidak valid"):
        rescore(path, qrels=qrels, ks=[5])


def test_unsupported_cutoff_is_rejected(tmp_path: Path) -> None:
    path, qrels, _ = make_run(tmp_path)
    with pytest.raises(ValueError, match="melebihi stored depth"):
        rescore(path, qrels=qrels, ks=[50])


def test_query_text_mismatch_is_rejected(tmp_path: Path) -> None:
    path, qrels, _ = make_run(tmp_path)
    payload = json.loads((path / "retrieval.json").read_text(encoding="utf-8"))
    payload["modes"]["hybrid"]["per_query"][0]["query"] = "different query"
    _rewrite_retrieval(path, payload)
    with pytest.raises(ValueError, match="query text tidak cocok"):
        rescore(path, qrels=qrels, ks=[5])


def test_ranking_outside_qrels_is_rejected(tmp_path: Path) -> None:
    path, qrels, _ = make_run(tmp_path)
    payload = json.loads((path / "retrieval.json").read_text(encoding="utf-8"))
    row = payload["modes"]["hybrid"]["per_query"][0]
    row["query_id"] = "q2"
    payload["meta"]["query_ids"] = ["q2"]
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    run["execution_identity"]["dataset"]["query_ids"] = ["q2"]
    run["execution_identity"]["dataset"]["query_ids_sha256"] = sha256_json(["q2"])
    run["execution_identity"]["execution_sha256"] = sha256_json(
        {key: value for key, value in run["execution_identity"].items() if key != "execution_sha256"}
    )
    _rewrite_retrieval(path, payload)
    write_json(path / "run.json", run)
    with pytest.raises(ValueError, match="di luar qrels|tidak valid"):
        rescore(path, qrels=qrels, ks=[5])


def test_skipped_query_is_reported_as_unused_not_missing(tmp_path: Path) -> None:
    path, qrels, _ = make_run(tmp_path)
    skipped = tmp_path / "skipped.jsonl"
    write_gold(skipped, [GoldQuery("q1", "one", "single_hop", True, (), ("A",))])
    result = rescore(path, qrels=skipped, ks=[5])
    assert result["result"]["eligible"] == 0
    assert result["result"]["skipped_queries"] == ["q1"]
    assert result["result"]["unused_rankings"] == ["q1"]
    assert result["result"]["missing_queries"] == []
