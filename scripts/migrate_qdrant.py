#!/usr/bin/env python3
"""Migrate the embedded Qdrant database to a standalone Qdrant server.

The embedded source is copied to a staging directory before it is opened, so a
Qdrant version bump can never rewrite the original store. Migration never
embeds again: point ids, payloads and vectors are copied as-is.

An existing target collection is only skipped after full integrity validation:
point count, complete id set, vector dimension and distance, payload identity
against the chunk parquet, and vector values within ``--tolerance``. A mismatch
fails with an actionable message; nothing is deleted unless ``--recreate`` is
passed explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pokerag.index.config import IndexConfig, load_index_config
from pokerag.retrieval.checks import verify_manifest
from pokerag.retrieval.corpus import chunks_path

DISTANCES = {"cosine": Distance.COSINE, "dot": Distance.DOT, "euclid": Distance.EUCLID}
DEFAULT_REPORT = ROOT / "artifacts/reports/qdrant-migration.json"
DEFAULT_STAGING = ROOT / "artifacts/tmp/qdrant-migrate"
TOLERANCE = 1e-6
BATCH = 256


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk_ids_for(cfg: IndexConfig, strategy: str) -> list[str]:
    path = chunks_path(cfg, strategy)
    if not path.exists():
        raise SystemExit(f"chunk parquet tidak ada: {path}")
    frame = pd.read_parquet(path, columns=["chunk_id", "role", "doc_id", "order"])
    frame = frame[frame["role"] != "parent"].copy()
    frame = frame.sort_values(["doc_id", "order"], kind="stable").reset_index(drop=True)
    return [str(value) for value in frame["chunk_id"].tolist()]


def stage_source(cfg: IndexConfig, staging: Path, *, force: bool = False) -> Path:
    source = cfg.qdrant_dir
    if not source.exists():
        raise SystemExit(f"database embedded tidak ada: {source}")
    target = staging / "qdrant"
    if staging.exists():
        if not force:
            raise SystemExit(
                f"staging sudah ada: {staging}. Hapus manual atau jalankan dengan --force-staging."
            )
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    return target


def distance_of(client: QdrantClient, name: str) -> tuple[int, str]:
    params = client.get_collection(name).config.params.vectors
    if isinstance(params, dict):  # named vectors are not used by this project
        raise SystemExit(f"{name}: named vectors tidak didukung")
    return int(params.size), str(params.distance).split(".")[-1].lower()


def all_ids(client: QdrantClient, name: str, batch: int = 512) -> list[int]:
    ids: list[int] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=batch,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        ids.extend(int(point.id) for point in points)
        if offset is None:
            break
    return sorted(ids)


def fetch(client: QdrantClient, name: str, ids: Sequence[int]) -> dict[int, tuple[dict, list[float]]]:
    points = client.retrieve(
        collection_name=name,
        ids=list(ids),
        with_payload=True,
        with_vectors=True,
    )
    result: dict[int, tuple[dict, list[float]]] = {}
    for point in points:
        vector = point.vector
        if not isinstance(vector, list):
            raise SystemExit(f"{name}: vektor titik {point.id} bukan list")
        result[int(point.id)] = (dict(point.payload or {}), [float(value) for value in vector])
    return result


def batches(values: Sequence[int], size: int = BATCH) -> Iterable[Sequence[int]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def digest_vectors(client: QdrantClient, name: str, ids: Sequence[int]) -> np.ndarray:
    rows: list[np.ndarray] = []
    for group in batches(ids, 512):
        fetched = fetch(client, name, group)
        for point_id in group:
            rows.append(np.asarray(fetched[point_id][1], dtype=np.float32))
    return np.vstack(rows)


def compare_collection(
    source: QdrantClient,
    target: QdrantClient,
    name: str,
    expected: int,
    payload_ids: Sequence[str],
    tolerance: float = TOLERANCE,
) -> dict:
    target_ids = all_ids(target, name)
    expected_ids = list(range(expected))
    if target_ids != expected_ids:
        missing = sorted(set(expected_ids) - set(target_ids))[:5]
        extra = sorted(set(target_ids) - set(expected_ids))[:5]
        raise SystemExit(
            f"{name}: id set tidak lengkap. kurang={missing} lebih={extra}. "
            "Jalankan ulang migrasi dengan --recreate hanya setelah target diperiksa."
        )

    source_dim, source_distance = distance_of(source, name)
    target_dim, target_distance = distance_of(target, name)
    if (target_dim, target_distance) != (source_dim, source_distance):
        raise SystemExit(
            f"{name}: dimensi/distance target {target_dim}/{target_distance} "
            f"berbeda dari sumber {source_dim}/{source_distance}."
        )

    max_diff = 0.0
    worst_id = None
    for group in batches(expected_ids):
        left = fetch(source, name, group)
        right = fetch(target, name, group)
        for point_id in group:
            payload_left, vector_left = left[point_id]
            payload_right, vector_right = right[point_id]
            if payload_left != payload_right:
                raise SystemExit(
                    f"{name}: payload titik {point_id} berbeda. "
                    f"kunci sumber={sorted(payload_left)} target={sorted(payload_right)}."
                )
            if payload_right.get("chunk_id") != payload_ids[point_id]:
                raise SystemExit(
                    f"{name}: payload titik {point_id} menunjuk chunk "
                    f"{payload_right.get('chunk_id')}, parquet mengharapkan {payload_ids[point_id]}."
                )
            if len(vector_left) != len(vector_right):
                raise SystemExit(f"{name}: panjang vektor titik {point_id} berbeda.")
            for left_value, right_value in zip(vector_left, vector_right):
                diff = abs(left_value - right_value)
                if diff > max_diff:
                    max_diff = diff
                    worst_id = point_id

    if max_diff > tolerance:
        raise SystemExit(
            f"{name}: selisih vektor {max_diff:.3e} pada titik {worst_id} "
            f"melebihi toleransi {tolerance:.1e}."
        )

    source_digest = hashlib.sha256(digest_vectors(source, name, expected_ids).tobytes()).hexdigest()
    target_digest = hashlib.sha256(digest_vectors(target, name, expected_ids).tobytes()).hexdigest()

    if len(payload_ids) != expected:
        raise SystemExit(
            f"{name}: parquet berisi {len(payload_ids)} chunk, manifest mengharapkan {expected}."
        )

    return {
        "points": expected,
        "dimension": target_dim,
        "distance": target_distance,
        "max_abs_diff": max_diff,
        "source_vectors_sha256": source_digest,
        "target_vectors_sha256": target_digest,
        "ids_sha256": sha256_text(json.dumps(expected_ids)),
    }


def ensure_collection(
    client: QdrantClient,
    name: str,
    dimension: int,
    distance: str,
    *,
    recreate: bool,
) -> bool:
    exists = client.collection_exists(name)
    if exists and not recreate:
        return False
    if exists and recreate:
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(
            size=dimension,
            distance=DISTANCES[distance],
            on_disk=True,
        ),
    )
    return True


def copy_points(source: QdrantClient, target: QdrantClient, name: str, batch: int = BATCH) -> int:
    offset = None
    copied = 0
    while True:
        points, offset = source.scroll(
            collection_name=name,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        if points:
            target.upsert(
                collection_name=name,
                points=[
                    PointStruct(id=point.id, vector=point.vector, payload=point.payload)
                    for point in points
                ],
                wait=True,
            )
            copied += len(points)
        if offset is None:
            break
    return copied


def migrate(args: argparse.Namespace) -> int:
    cfg = load_index_config(Path(args.config))
    staging = Path(args.staging)
    staged = stage_source(cfg, staging, force=args.force_staging)
    target_client = QdrantClient(url=args.url)

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(cfg.qdrant_dir),
            "staged_path": str(staged),
            "meta_sha256": sha256_file(staged / "meta.json"),
            "config": str(args.config),
        },
        "target": {"url": args.url},
        "tolerance": args.tolerance,
        "collections": [],
    }

    source_client = QdrantClient(path=str(staged))
    try:
        for strategy in args.strategies:
            manifest = verify_manifest(cfg, strategy)
            name = cfg.collection_name(strategy)
            expected = int(manifest["counts"]["points"])
            payload_ids = chunk_ids_for(cfg, strategy)
            dimension = int(manifest["embedder"]["dimension"])
            distance = str(manifest.get("qdrant", {}).get("distance", "cosine"))
            started = time.perf_counter()

            exists = target_client.collection_exists(name)
            if exists and not args.recreate:
                stats = compare_collection(
                    source_client, target_client, name, expected, payload_ids, args.tolerance
                )
                status = "validated"
            else:
                ensure_collection(
                    target_client, name, dimension, distance, recreate=args.recreate
                )
                copied = copy_points(source_client, target_client, name)
                if copied != expected:
                    raise SystemExit(
                        f"{name}: tersalin {copied} titik, manifest mengharapkan {expected}."
                    )
                stats = compare_collection(
                    source_client, target_client, name, expected, payload_ids, args.tolerance
                )
                status = "migrated"

            manifest_vectors = manifest.get("vectors_sha256")
            stats.update(
                {
                    "collection": name,
                    "strategy": strategy,
                    "status": status,
                    "manifest_vectors_sha256": manifest_vectors,
                    "source_vectors_match_manifest": stats["source_vectors_sha256"]
                    == manifest_vectors,
                    "manifest_vectors_match": stats["target_vectors_sha256"] == manifest_vectors,
                    "note": (
                        "manifest vectors_sha256 dihitung sebelum Qdrant menormalisasi "
                        "vektor cosine; kecocokan target divalidasi terhadap sumber "
                        "dengan toleransi --tolerance"
                    ),
                    "seconds": round(time.perf_counter() - started, 2),
                }
            )
            report["collections"].append(stats)
            print(
                f"{name}: {status} {stats['points']} titik, max_diff={stats['max_abs_diff']:.2e}, "
                f"vectors_match={stats['manifest_vectors_match']}"
            )
    finally:
        source_client.close()
        target_client.close()

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"manifest migrasi: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/index.serve.yaml")
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    parser.add_argument(
        "--strategies", default="fixed,heading,hierarchical", help="dipisah koma"
    )
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--staging", default=str(DEFAULT_STAGING))
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--force-staging", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    return migrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
