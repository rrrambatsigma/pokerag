"""Adapter readiness for B5/A4 without loading or training weights."""

from __future__ import annotations

from pathlib import Path

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import read_json
from pokerag.llm.config import load_ladder


def adapter_readiness(
    root: str | Path,
    *,
    ladder_path: str | Path = "configs/ladder.yaml",
    variant: str = "B5",
    seed: int = 7,
) -> dict:
    root = Path(root).resolve()
    ladder_path = Path(ladder_path)
    if not ladder_path.is_absolute():
        ladder_path = root / ladder_path
    ladder = load_ladder(ladder_path)
    config = ladder.configs[variant]
    if not config.adapter.enabled or not config.adapter.path:
        return {"required": False, "ok": True, "variant": variant, "seed": seed, "problems": []}
    path = (ladder_path.resolve().parent.parent / config.adapter.path.format(seed=seed)).resolve()
    problems: list[str] = []
    for name in ("adapter_config.json", "adapter_model.safetensors", "training.json"):
        if not (path / name).is_file():
            problems.append(f"adapter file tidak ada: {name}")
    training = read_json(path / "training.json") if (path / "training.json").is_file() else {}
    adapter_config = read_json(path / "adapter_config.json") if (path / "adapter_config.json").is_file() else {}
    if training.get("base_model") != ladder.base_model.model_id:
        problems.append("base_model adapter tidak cocok dengan ladder")
    if training.get("base_revision") != ladder.base_model.revision:
        problems.append("base_revision adapter tidak cocok dengan ladder")
    if training.get("seed") != seed:
        problems.append(f"seed adapter {training.get('seed')} != {seed}")
    base_name = adapter_config.get("base_model_name_or_path")
    if base_name and base_name != ladder.base_model.model_id:
        problems.append("adapter_config base model tidak cocok")
    dataset = training.get("dataset") or {}
    for split, key in (("train", "train_sha256"), ("val", "val_sha256")):
        value = dataset.get(split)
        expected = dataset.get(key)
        if not value or not expected:
            problems.append(f"training dataset {split} tidak tercatat")
            continue
        dataset_path = Path(value)
        if not dataset_path.is_absolute():
            dataset_path = root / dataset_path
        if not dataset_path.is_file():
            problems.append(f"training dataset {split} tidak ada: {dataset_path}")
        elif sha256_file(dataset_path) != expected:
            problems.append(f"training dataset {split} hash tidak cocok")
    approval_path = path / "approval.json"
    approval = read_json(approval_path) if approval_path.is_file() else None
    approved = bool(approval and approval.get("approved") is True)
    if not approved:
        problems.append("approval adapter belum ada")
    elif approval.get("base_revision") != ladder.base_model.revision:
        problems.append("approval base revision tidak cocok")
    sft_v2_review = _sft_v2_review_status(root)
    return {
        "required": True,
        "ok": not problems,
        "variant": variant,
        "seed": seed,
        "path": str(path),
        "approved": approved,
        "approval_path": str(approval_path),
        "sft_v2_review": sft_v2_review,
        "problems": problems,
    }


def _sft_v2_review_status(root: Path) -> dict:
    reviewer = root / "artifacts/sft/v2/reviewer.json"
    exports = sorted(
        list((root / "artifacts/sft/v2").glob("sft-verified-*.jsonl"))
        + list((root / "artifacts/answers").glob("sft-verified-*.jsonl"))
    )
    return {
        "reviewer_payload_exists": reviewer.is_file(),
        "decision_export_exists": bool(exports),
        "exports": [str(path) for path in exports],
        "status": "export_found" if exports else "pending_no_decision_export",
    }
