from __future__ import annotations

from pathlib import Path

from pokerag.experiments.adapters import adapter_readiness

ROOT = Path(__file__).resolve().parents[2]


def test_b5_r7_is_recognized_but_not_approved() -> None:
    report = adapter_readiness(ROOT, ladder_path="configs/ladder.yaml", variant="B5", seed=7)
    assert report["required"] is True
    assert report["ok"] is False
    assert report["approved"] is False
    assert any("approval" in problem for problem in report["problems"])
    assert report["sft_v2_review"]["status"] in ("pending_no_decision_export", "export_found")


def test_missing_adapter_seed_is_not_ready() -> None:
    report = adapter_readiness(ROOT, ladder_path="configs/ladder.yaml", variant="B5", seed=17)
    assert report["ok"] is False
    assert any("adapter file" in problem for problem in report["problems"])
