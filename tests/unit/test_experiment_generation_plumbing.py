from __future__ import annotations

from pathlib import Path

from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold
from pokerag.experiments.runner import run_experiment
from pokerag.experiments.spec import ConditionSpec, DatasetSpec, ExperimentSpec

ROOT = Path(__file__).resolve().parents[2]


def prepare_root(root: Path) -> None:
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    for name in ("configs", "artifacts/indexes", "artifacts/adapters"):
        target = root / name
        source = ROOT / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)

def test_a3_like_generation_plumbing_runs_two_conditions(tmp_path: Path, monkeypatch) -> None:
    prepare_root(tmp_path)
    queries = tmp_path / "queries.jsonl"
    qrels = tmp_path / "qrels.jsonl"
    write_jsonl(queries, [{"query_id": "q1", "text": "one"}])
    write_gold(qrels, [GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d1", (GoldSpan(0, 10),)),), ("A",))])
    spec = ExperimentSpec(
        id="a3-plumbing",
        title="a3 plumbing",
        kind="generation",
        stage="dev",
        dataset=DatasetSpec(name="dev", dataset="dev", split="dev", queries=str(queries), qrels=str(qrels)),
        conditions=[
            ConditionSpec(id="on", variant="B4", protocol="ladder_generation_v1"),
            ConditionSpec(id="off", variant="B4", protocol="a3_verifier_ablation_v1", overrides={"verifier": False}),
        ],
        seeds=[7],
        fixed={"retrieval_config": "configs/retrieval.qdrant.yaml"},
    )

    import pokerag.experiments.runner as runner

    def fake_run_variant(**kwargs):
        out_root = Path(kwargs["out_root"])
        run_dir = out_root / f"{kwargs['variant_name']}-r{int(kwargs['run_index']):02d}"
        run_dir.mkdir(parents=True)
        write_json(run_dir / "manifest.json", {"extra": {"effective": {}}})
        write_jsonl(run_dir / "predictions.jsonl", [{"query_id": "q1", "text": "ok"}])
        write_jsonl(run_dir / "requests.jsonl", [{"query_id": "q1"}])
        return run_dir

    monkeypatch.setattr(runner, "run_variant", fake_run_variant)
    result = run_experiment(spec, root=tmp_path)
    assert result["result"]["executed"] == 2
    assert result["result"]["failed"] == 0
