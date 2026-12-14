from __future__ import annotations

from pathlib import Path

from pokerag.core.hashing import sha256_file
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
        "meta": {"query_ids": ["q1"], "evaluator": "gold", "mode": "hybrid"},
        "usable": 1,
        "skipped": 0,
        "modes": {"hybrid": {"per_query": [{
            "query_id": "q1",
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
