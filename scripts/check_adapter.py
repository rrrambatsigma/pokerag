#!/usr/bin/env python3
"""Validate a trained B5 adapter before it is used for inference.

Training happens on Colab/Kaggle; the adapter is copied back here. This script
checks the things that silently break a run later: a missing weights file, a
seed/revision mismatch, or a training log whose validation loss never improved.

Usage:
    python scripts/check_adapter.py --path artifacts/adapters/B5-r7
    python scripts/check_adapter.py --path artifacts/adapters/B5-r17 --expect-seed 17
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
LOG = "training.json"
DEFAULT_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def human(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return f"{size:.1f} GB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--expect-seed", type=int, default=None)
    parser.add_argument("--expect-revision", default=DEFAULT_REVISION)
    parser.add_argument("--expect-epochs", type=int, default=3)
    parser.add_argument(
        "--min-trainable-ratio",
        type=float,
        default=0.0001,
        help="LoRA biasanya 0,1-5%% dari parameter base model",
    )
    args = parser.parse_args(argv)

    root: Path = args.path
    errors: list[str] = []
    warnings: list[str] = []

    if not root.is_dir():
        print(f"gagal: folder tidak ada: {root}", file=sys.stderr)
        return 1

    weights = root / WEIGHTS
    config = root / CONFIG
    log = root / LOG

    for path, name in ((weights, WEIGHTS), (config, CONFIG), (log, LOG)):
        if not path.is_file():
            errors.append(f"{name} tidak ada")
        elif path.stat().st_size == 0:
            errors.append(f"{name} kosong")

    if weights.is_file():
        print(f"bobot   : {human(weights.stat().st_size)}")
    if config.is_file():
        try:
            payload = json.loads(config.read_text(encoding="utf-8-sig"))
            print(
                "lora    : r={r} alpha={a} dropout={d}".format(
                    r=payload.get("r"),
                    a=payload.get("lora_alpha"),
                    d=payload.get("lora_dropout"),
                )
            )
            targets = payload.get("target_modules") or []
            if targets:
                print(f"target  : {', '.join(map(str, targets))}")
            base = str(payload.get("base_model_name_or_path") or "")
            if base and "Qwen2.5-1.5B" not in base:
                warnings.append(f"base model bukan Qwen2.5-1.5B: {base}")
        except json.JSONDecodeError as error:
            errors.append(f"{CONFIG} bukan JSON valid: {error}")

    summary: dict = {}
    if log.is_file():
        try:
            summary = json.loads(log.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            errors.append(f"{LOG} bukan JSON valid: {error}")

    if summary:
        seed = summary.get("seed")
        revision = str(summary.get("base_revision") or "")
        print(f"seed    : {seed}")
        print(f"revisi  : {revision[:12]}")
        print(f"contoh  : train={summary.get('n_train')} val={summary.get('n_val')}")
        ratio = summary.get("trainable_ratio")
        if isinstance(ratio, (int, float)):
            print(f"trainable: {ratio * 100:.3f}%")
            if ratio < args.min_trainable_ratio:
                warnings.append("trainable_ratio sangat kecil; adapter mungkin tidak terpasang")
            if ratio > 0.10:
                warnings.append("trainable_ratio > 10%; LoRA biasanya jauh lebih kecil")
        vram = summary.get("peak_vram_gb")
        if isinstance(vram, (int, float)):
            print(f"peak VRAM: {vram} GB")
            if vram > 15.5:
                warnings.append("VRAM hampir penuh; run berikutnya bisa OOM")

        if args.expect_seed is not None and seed != args.expect_seed:
            errors.append(f"seed {seed} != yang diharapkan {args.expect_seed}")
        if revision and not revision.startswith(args.expect_revision[:12]):
            errors.append(f"base_revision {revision[:12]} != {args.expect_revision[:12]}")

        history = summary.get("history") or []
        if len(history) != args.expect_epochs:
            warnings.append(f"{len(history)} epoch tercatat, diharapkan {args.expect_epochs}")
        for row in history:
            print(
                "epoch {epoch}: train_loss={train_loss} val_loss={val_loss} "
                "steps={optimizer_steps} ({elapsed_s}s)".format(**row)
            )
        if len(history) >= 2:
            first = history[0].get("val_loss")
            last = history[-1].get("val_loss")
            if isinstance(first, (int, float)) and isinstance(last, (int, float)):
                if last < first:
                    print(f"val_loss turun: {first} -> {last}")
                else:
                    warnings.append(f"val_loss tidak turun ({first} -> {last}); cek overfit")

    for warning in warnings:
        print(f"peringatan: {warning}")
    for error in errors:
        print(f"gagal: {error}", file=sys.stderr)

    if errors:
        return 1
    print("ok: adapter siap dipakai")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
