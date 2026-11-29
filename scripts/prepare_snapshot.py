#!/usr/bin/env python3
"""Place bootstrapped artifacts where the retriever expects them.

``scripts/fetch_artifacts.py`` downloads into ``artifacts/raw/``, but the index
configs read the snapshot from ``artifacts/corpus/<snapshot>/``. This script
bridges the two layouts and then verifies the files the retriever actually
opens.

Idempotent: existing target files are left untouched, so it is safe to re-run
after a partial download.

Usage:
    python scripts/prepare_snapshot.py
    python scripts/prepare_snapshot.py --check-only
    python scripts/prepare_snapshot.py --artifacts artifacts --snapshot pokerag-corpus-v2
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

STRATEGIES = ("fixed", "heading", "hierarchical")


def human(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return f"{size:.1f} GB"


def place_dir(source: Path, target: Path) -> str:
    if target.is_dir() and any(target.iterdir()):
        return "sudah ada"
    if not source.is_dir():
        return "sumber tidak ada"
    shutil.copytree(source, target, dirs_exist_ok=True)
    return "disalin"


def place_file(source: Path, target: Path) -> str:
    if target.is_file():
        return "sudah ada"
    if not source.is_file():
        return "sumber tidak ada"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return "disalin"


def verify(snapshot: Path) -> list[str]:
    problems: list[str] = []
    if not (snapshot / "documents.parquet").is_file():
        problems.append(f"documents.parquet tidak ada di {snapshot}")
    for strategy in STRATEGIES:
        path = snapshot / "chunks" / f"{strategy}.parquet"
        if not path.is_file():
            problems.append(f"chunks/{strategy}.parquet tidak ada")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--snapshot", default="pokerag-corpus-v2")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="hanya verifikasi, tidak menyalin apa pun",
    )
    args = parser.parse_args(argv)

    raw: Path = args.artifacts / "raw"
    snapshot: Path = args.artifacts / "corpus" / args.snapshot
    snapshot.mkdir(parents=True, exist_ok=True)

    actions: list[tuple[str, str]] = []
    if not args.check_only:
        actions.append(
            ("chunks/", place_dir(raw / "chunks", snapshot / "chunks"))
        )
        actions.append(
            (
                "documents.parquet",
                place_file(raw / "documents.parquet", snapshot / "documents.parquet"),
            )
        )
        actions.append(
            (
                "chunks_manifest.json",
                place_file(
                    raw / "manifests" / "chunks_manifest.json",
                    snapshot / "chunks_manifest.json",
                ),
            )
        )
        actions.append(
            (
                "snapshot.json",
                place_file(
                    raw / "manifests" / "snapshot.json",
                    snapshot / "snapshot.json",
                ),
            )
        )
        for name, action in actions:
            print(f"{name:<22} {action}")

    print(f"\nsnapshot: {snapshot}")
    for strategy in STRATEGIES:
        path = snapshot / "chunks" / f"{strategy}.parquet"
        size = human(path.stat().st_size) if path.is_file() else "-"
        print(f"  {strategy:<14} {size}")
    documents = snapshot / "documents.parquet"
    print(
        f"  {'documents':<14} {human(documents.stat().st_size) if documents.is_file() else '-'}"
    )

    problems = verify(snapshot)
    if problems:
        for problem in problems:
            print(f"gagal: {problem}", file=sys.stderr)
        print(
            "\njangan lanjut sebelum artefak lengkap; jalankan "
            "`python scripts/fetch_artifacts.py --extract` dulu",
            file=sys.stderr,
        )
        return 1
    print("\nok: snapshot siap dipakai retriever")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
