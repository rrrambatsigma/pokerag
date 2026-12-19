from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import write_json
from pokerag.experiments.adapters import adapter_readiness
from pokerag.llm.config import load_ladder

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def adapter_root(tmp_path):
    config = tmp_path / "configs/ladder.yaml"
    config.parent.mkdir()
    shutil.copyfile(ROOT / "configs/ladder.yaml", config)
    shutil.copytree(ROOT / "configs/prompts", config.parent / "prompts")
    ladder = load_ladder(config)
    adapter = tmp_path / ladder.configs["B5"].adapter.path.format(seed=7)
    adapter.mkdir(parents=True)
    dataset = {}
    for split in ("train", "val"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text("{}\n")
        dataset[split] = path.name
        dataset[f"{split}_sha256"] = sha256_file(path)
    write_json(adapter / "training.json", {
        "base_model": ladder.base_model.model_id,
        "base_revision": ladder.base_model.revision,
        "seed": 7,
        "dataset": dataset,
    })
    write_json(adapter / "adapter_config.json", {
        "base_model_name_or_path": ladder.base_model.model_id,
    })
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    return tmp_path, adapter, ladder.base_model.revision


def test_b5_r7_is_recognized_but_not_approved(adapter_root):
    root, _, _ = adapter_root
    report = adapter_readiness(root, seed=7)
    assert report["required"] is True
    assert report["ok"] is False
    assert report["approved"] is False
    assert report["problems"] == ["approval adapter belum ada"]
    assert report["sft_v2_review"]["status"] == "pending_no_decision_export"


def test_missing_adapter_seed_is_not_ready(adapter_root):
    root, _, _ = adapter_root
    report = adapter_readiness(root, seed=17)
    assert report["ok"] is False
    assert any("adapter file" in problem for problem in report["problems"])


def test_approved_adapter_is_ready_and_dataset_tampering_is_rejected(adapter_root):
    root, adapter, revision = adapter_root
    write_json(adapter / "approval.json", {
        "approved": True, "base_revision": revision,
    })
    assert adapter_readiness(root, seed=7)["ok"] is True
    (root / "train.jsonl").write_text("changed")
    report = adapter_readiness(root, seed=7)
    assert report["ok"] is False
    assert "training dataset train hash tidak cocok" in report["problems"]
