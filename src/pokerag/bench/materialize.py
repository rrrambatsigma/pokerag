"""Materialize benchmark qrels with explicit addendum provenance.

The source exports are never edited. This module produces derived qrels for the
experiment framework:

* Core augmented: adjudicated rows plus approved post-pool curator additions.
* Core pool-only: adjudicated rows only. Queries without positive pool evidence
  stay answerable but have no gold documents, so retrieval denominators exclude
  them without relabelling them as unanswerable.
* Complex augmented: adjudicated rows. Its curator evidence was added to the
  blind pool before annotation, so it is part of the adjudicated evidence.
* Complex pool-only: the same rows minus the 12 pre-pool curator additions.

Files are written under ``data/benchmark/qrels/test-*.jsonl``. Those paths match
the repository's ``test*.jsonl`` ignore rule and must not be committed. The lock
manifest contains only hashes, counts and provenance, never passage text.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import read_json, write_json
from pokerag.eval.qrels import (
    ExportRow,
    GoldQuery,
    build_gold,
    build_gold_with_addendum,
    load_queries,
    read_export,
    write_gold,
)

FORMAT = "pokerag-benchmark-lock-v1"
DEFAULT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = "data/benchmark/qrels"
CORE_QRELS = "artifacts/answers/qrels-merged.jsonl"
CORE_QUERIES = "../pokerag-annotator/data/queries.csv"
COMPLEX_QRELS = "artifacts/complex/qrels-adjudicated.jsonl"
COMPLEX_QUERIES = "../pokerag-annotator/data/complex-queries.csv"
COMPLEX_CURATOR = "artifacts/complex/pool/curator-additions.json"
SNAPSHOT = "artifacts/corpus/pokerag-corpus-v2"


def _rows(path: Path) -> list[ExportRow]:
    return read_export(path)


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return os.path.relpath(path, root)


def _main_annotator(rows: Sequence[ExportRow]) -> str:
    names = Counter(row.annotator for row in rows if row.role != "addendum")
    if not names:
        raise ValueError("tidak ada annotator adjudikasi")
    return names.most_common(1)[0][0]


def _chunk_index(snapshot: Path) -> dict[str, dict]:
    path = snapshot / "chunks/heading.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"chunk heading tidak ada: {path}")
    return {
        str(row["chunk_id"]): row
        for row in pq.read_table(path).to_pylist()
    }


def write_source_register(snapshot: Path, out_path: Path) -> Path:
    """Write a source register without any document body text."""
    table = pq.read_table(snapshot / "documents.parquet")
    rows = table.to_pylist()
    preferred = [
        "doc_id",
        "pageid",
        "revid",
        "title",
        "url",
        "rev_timestamp",
        "api_sha1",
        "content_sha256",
        "license_name",
        "license_url",
        "allow_retrieval",
        "allow_redistribute",
        "allow_ft_training",
        "attribution",
    ]
    fields = [field for field in preferred if rows and field in rows[0]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    return out_path


def _doc_index(snapshot: Path) -> dict[str, dict]:
    path = snapshot / "documents.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"documents.parquet tidak ada: {path}")
    return {
        str(row["doc_id"]): row
        for row in pq.read_table(path, columns=["doc_id", "revid", "title"]).to_pylist()
    }


def _normal(text: str) -> str:
    return " ".join(str(text).split())


def validate_rows(
    rows: Sequence[ExportRow],
    queries: dict,
    *,
    chunks: dict[str, dict],
    docs: dict[str, dict],
    dataset: str,
) -> list[dict]:
    """Return every discrepancy; never correct the source annotations."""
    problems: list[dict] = []
    seen: set[tuple[str, str]] = set()
    summaries: dict[str, ExportRow] = {}
    for row in rows:
        if not row.query_id:
            problems.append({"dataset": dataset, "reason": "query_id kosong"})
            continue
        meta = queries.get(row.query_id)
        if meta is None:
            problems.append(
                {"dataset": dataset, "query_id": row.query_id, "reason": "query tidak ada di query set"}
            )
        elif row.query_text and _normal(meta.text) != _normal(row.query_text):
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "reason": "query_text tidak cocok dengan query set",
                }
            )
        if row.doc_id is None:
            summaries.setdefault(row.query_id, row)
            continue
        if row.chunk_id is None:
            problems.append(
                {"dataset": dataset, "query_id": row.query_id, "reason": "passage tanpa chunk_id"}
            )
            continue
        key = (row.query_id, str(row.chunk_id))
        if key in seen:
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "chunk_id": row.chunk_id,
                    "reason": "duplikat (query_id, chunk_id)",
                }
            )
        seen.add(key)
        chunk = chunks.get(str(row.chunk_id))
        if chunk is None:
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "chunk_id": row.chunk_id,
                    "reason": "chunk tidak ada di snapshot",
                }
            )
            continue
        if str(chunk["doc_id"]) != str(row.doc_id):
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "chunk_id": row.chunk_id,
                    "reason": "doc_id tidak cocok",
                }
            )
        if row.revid is not None and int(row.revid) != int(chunk["revid"]):
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "chunk_id": row.chunk_id,
                    "reason": "revid tidak cocok",
                }
            )
        if row.start is not None and row.end is not None:
            if int(row.start) != int(chunk["char_start"]) or int(row.end) != int(chunk["char_end"]):
                problems.append(
                    {
                        "dataset": dataset,
                        "query_id": row.query_id,
                        "chunk_id": row.chunk_id,
                        "reason": "offset tidak cocok",
                    }
                )
        if row.quote and _normal(row.quote) not in _normal(str(chunk["text"])):
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "chunk_id": row.chunk_id,
                    "reason": "quote tidak ditemukan di chunk",
                }
            )
        if row.level not in (0, 1, 2):
            problems.append(
                {
                    "dataset": dataset,
                    "query_id": row.query_id,
                    "chunk_id": row.chunk_id,
                    "reason": f"relevance_level tidak valid: {row.level}",
                }
            )
    for query_id in queries:
        if query_id not in summaries:
            problems.append(
                {"dataset": dataset, "query_id": query_id, "reason": "query summary tidak ada"}
            )
    return problems


def _gold_counts(golds: Sequence[GoldQuery]) -> dict:
    return {
        "queries": len(golds),
        "answerable": sum(1 for gold in golds if gold.answerable),
        "unanswerable": sum(1 for gold in golds if not gold.answerable),
        "skipped": sum(1 for gold in golds if gold.answerable and not gold.gold),
        "gold_docs": sum(len(gold.gold) for gold in golds),
        "gold_spans": sum(len(doc.spans) for gold in golds for doc in gold.gold),
        "levels": dict(
            Counter(
                span.level
                for gold in golds
                for doc in gold.gold
                for span in doc.spans
            )
        ),
    }


def _source_row_provenance(rows: Sequence[ExportRow], dataset: str) -> list[dict]:
    return [
        {
            "dataset": dataset,
            "query_id": row.query_id,
            "chunk_id": row.chunk_id,
            "doc_id": row.doc_id,
            "revid": row.revid,
            "start": row.start,
            "end": row.end,
            "level": row.level,
            "role": row.role,
            "annotator": row.annotator,
        }
        for row in rows
        if row.chunk_id is not None
    ]


def _write_dataset(
    *,
    name: str,
    rows: Sequence[ExportRow],
    queries_path: Path,
    out_dir: Path,
    snapshot: Path,
    mode: str,
    curator: set[tuple[str, str]] | None = None,
) -> dict:
    queries = load_queries(queries_path)
    chunks = _chunk_index(snapshot)
    docs = _doc_index(snapshot)
    problems = validate_rows(rows, queries, chunks=chunks, docs=docs, dataset=name)
    if mode == "core-augmented":
        base = _main_annotator(rows)
        golds, diagnostics = build_gold_with_addendum(rows, queries, annotator=base)
    else:
        diagnostics = []
        filtered = [row for row in rows if row.role != "addendum"]
        if curator:
            filtered = [
                row
                for row in filtered
                if row.chunk_id is None or (row.query_id, str(row.chunk_id)) not in curator
            ]
        base = _main_annotator(filtered)
        golds = build_gold({base: list(filtered)}, queries, policy="single", annotator=base)
    qrels_path = out_dir / f"test-{name}.jsonl"
    write_gold(qrels_path, golds)
    counts = _gold_counts(golds)
    provenance = {
        "dataset": name,
        "mode": mode,
        "queries": str(queries_path),
        "qrels": str(qrels_path),
        "query_count": len(queries),
        "counts": counts,
        "addendum_diagnostics": diagnostics,
        "rows_with_curator_evidence": sum(
            1
            for row in rows
            if curator and row.chunk_id is not None and (row.query_id, str(row.chunk_id)) in curator
        ),
        "provenance_rows": _source_row_provenance(rows, name),
    }
    return {
        "name": name,
        "mode": mode,
        "queries_path": str(queries_path),
        "qrels_path": str(qrels_path),
        "queries_sha256": sha256_file(queries_path),
        "qrels_sha256": sha256_file(qrels_path),
        "counts": counts,
        "problems": problems,
        "addendum_diagnostics": diagnostics,
        "provenance": provenance,
    }


def materialize(
    root: str | Path = DEFAULT_ROOT,
    *,
    out_dir: str | Path = DEFAULT_OUT,
    core_qrels: str | Path = CORE_QRELS,
    core_queries: str | Path = CORE_QUERIES,
    complex_qrels: str | Path = COMPLEX_QRELS,
    complex_queries: str | Path = COMPLEX_QUERIES,
    complex_curator: str | Path = COMPLEX_CURATOR,
    snapshot: str | Path = SNAPSHOT,
) -> dict:
    root = Path(root).resolve()
    out = (root / out_dir).resolve() if not Path(out_dir).is_absolute() else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    snapshot_path = (root / snapshot).resolve() if not Path(snapshot).is_absolute() else Path(snapshot)
    core_q = (root / core_qrels).resolve() if not Path(core_qrels).is_absolute() else Path(core_qrels)
    core_qs = (root / core_queries).resolve() if not Path(core_queries).is_absolute() else Path(core_queries)
    complex_q = (root / complex_qrels).resolve() if not Path(complex_qrels).is_absolute() else Path(complex_qrels)
    complex_qs = (root / complex_queries).resolve() if not Path(complex_queries).is_absolute() else Path(complex_queries)
    curator_path = (root / complex_curator).resolve() if not Path(complex_curator).is_absolute() else Path(complex_curator)
    for path in (core_q, core_qs, complex_q, complex_qs, snapshot_path):
        if not path.exists():
            raise FileNotFoundError(f"materialization source tidak ada: {path}")
    curator_payload = read_json(curator_path) if curator_path.exists() else {"additions": []}
    curator = {
        (str(item["query_id"]), str(item["chunk_id"]))
        for item in curator_payload.get("additions", [])
    }
    core_rows = _rows(core_q)
    complex_rows = _rows(complex_q)
    datasets = {}
    datasets["core-augmented"] = _write_dataset(
        name="core",
        rows=core_rows,
        queries_path=core_qs,
        out_dir=out,
        snapshot=snapshot_path,
        mode="core-augmented",
    )
    datasets["core-pool"] = _write_dataset(
        name="core-pool",
        rows=core_rows,
        queries_path=core_qs,
        out_dir=out,
        snapshot=snapshot_path,
        mode="core-pool",
    )
    datasets["complex"] = _write_dataset(
        name="complex",
        rows=complex_rows,
        queries_path=complex_qs,
        out_dir=out,
        snapshot=snapshot_path,
        mode="complex",
        curator=set(),
    )
    datasets["complex-pool"] = _write_dataset(
        name="complex-pool",
        rows=complex_rows,
        queries_path=complex_qs,
        out_dir=out,
        snapshot=snapshot_path,
        mode="complex-pool",
        curator=curator,
    )
    core_problems = datasets["core-augmented"]["problems"]
    complex_problems = datasets["complex"]["problems"]
    snap = read_json(root / "artifacts/raw/manifests/snapshot.json") if (root / "artifacts/raw/manifests/snapshot.json").exists() else {}
    index_versions = {}
    for strategy in ("fixed", "heading", "hierarchical"):
        path = root / f"artifacts/indexes/{strategy}/manifest.json"
        if path.exists():
            index_versions[strategy] = read_json(path).get("index_version")
    for dataset in datasets.values():
        dataset["query_text_problems"] = []
    source_register_path = root / "data/benchmark/source-register.csv"
    write_source_register(snapshot_path, source_register_path)
    lock = {
        "format": FORMAT,
        "status": "provisional",
        "authorized": False,
        "root": ".",
        "snapshot": snap.get("snapshot_id") or snap.get("name"),
        "snapshot_name": snap.get("name"),
        "index_versions": index_versions,
        "sources": {
            "core_qrels": {"path": _rel(root, core_q), "sha256": sha256_file(core_q)},
            "core_queries": {"path": _rel(root, core_qs), "sha256": sha256_file(core_qs)},
            "complex_qrels": {"path": _rel(root, complex_q), "sha256": sha256_file(complex_q)},
            "complex_queries": {"path": _rel(root, complex_qs), "sha256": sha256_file(complex_qs)},
            "complex_curator": {"path": _rel(root, curator_path), "sha256": sha256_file(curator_path) if curator_path.exists() else None},
            "snapshot": {"path": _rel(root, snapshot_path), "snapshot_id": snap.get("snapshot_id"), "name": snap.get("name")},
            "source_register": {"path": _rel(root, source_register_path), "sha256": sha256_file(source_register_path)},
        },
        "datasets": {
            key: {
                "mode": value["mode"],
                "queries_path": _rel(root, Path(value["queries_path"])),
                "qrels_path": _rel(root, Path(value["qrels_path"])),
                "queries_sha256": value["queries_sha256"],
                "qrels_sha256": value["qrels_sha256"],
                "counts": value["counts"],
                "problems": value["problems"],
                "addendum_diagnostics": value["addendum_diagnostics"],
            }
            for key, value in datasets.items()
        },
        "provenance": {
            "core": {
                "policy": "approved curator additions are supplementary evidence; they are not an independent annotator",
                "addendum_rows": sum(1 for row in core_rows if row.role == "addendum"),
                "adjudicated_annotator": _main_annotator(core_rows),
                "preserved_answerability": datasets["core-augmented"]["counts"]["answerable"],
                "pool_only_skipped": datasets["core-pool"]["counts"]["skipped"],
            },
            "complex": {
                "policy": "curator evidence was included in the blind pool before annotation",
                "curator_additions": len(curator),
                "adjudicated_annotator": _main_annotator(complex_rows),
                "preserved_answerability": datasets["complex"]["counts"]["answerable"],
            },
        },
        "problems": core_problems + complex_problems,
    }
    lock_path = out / "test.lock.json"
    write_json(lock_path, lock)
    for dataset in datasets.values():
        provenance_path = out / f"test-{dataset['name']}.provenance.json"
        write_json(provenance_path, dataset["provenance"])
    return {
        "out_dir": str(out),
        "lock_path": str(lock_path),
        "source_register_path": str(source_register_path),
        "lock": lock,
        "datasets": datasets,
    }


def verify_lock(path: str | Path, root: str | Path | None = None) -> list[str]:
    root = Path(root) if root is not None else Path.cwd()
    lock = read_json(Path(path))
    problems: list[str] = []
    for key, entry in lock.get("datasets", {}).items():
        qrels = root / entry["qrels_path"]
        queries = root / entry["queries_path"]
        if not qrels.is_file() or sha256_file(qrels) != entry["qrels_sha256"]:
            problems.append(f"{key}: qrels hash tidak cocok")
        if not queries.is_file() or sha256_file(queries) != entry["queries_sha256"]:
            problems.append(f"{key}: queries hash tidak cocok")
    for key, entry in lock.get("sources", {}).items():
        if not entry.get("sha256"):
            continue
        path = Path(entry["path"])
        if not path.is_absolute():
            path = root / path
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            problems.append(f"{key}: source hash tidak cocok")
    return problems
