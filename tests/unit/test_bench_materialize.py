from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pokerag.bench.materialize import materialize, verify_lock
from pokerag.eval.qrels import load_gold


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def write_snapshot(root: Path) -> Path:
    snapshot = root / "artifacts/corpus/test-snapshot"
    (snapshot / "chunks").mkdir(parents=True)
    docs = pa.table({
        "doc_id": ["d1", "d2", "d3"],
        "revid": [1, 2, 3],
        "title": ["One", "Two", "Three"],
    })
    pq.write_table(docs, snapshot / "documents.parquet")
    chunks = pa.table({
        "chunk_id": ["c1", "c2", "c3"],
        "doc_id": ["d1", "d2", "d3"],
        "revid": [1, 2, 3],
        "char_start": [0, 0, 0],
        "char_end": [10, 10, 10],
        "text": ["base evidence", "curator evidence", "other"],
    })
    pq.write_table(chunks, snapshot / "chunks/heading.parquet")
    return snapshot


def write_queries(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "text", "slice"])
        writer.writeheader()
        for query_id, text in rows:
            writer.writerow({"query_id": query_id, "text": text, "slice": "single_hop"})


def test_core_addendum_is_supplementary_and_pool_keeps_skipped(tmp_path: Path) -> None:
    root = tmp_path
    snapshot = write_snapshot(root)
    queries = root / "annotator/queries.csv"
    complex_queries = root / "annotator/complex.csv"
    write_queries(queries, [("q1", "One?"), ("q2", "Two?"), ("q3", "Three?")])
    write_queries(complex_queries, [("c1", "Complex?")])
    core = root / "core.jsonl"
    complex_qrels = root / "complex.jsonl"
    write_jsonl(core, [
        {"query_id": "q1", "query_text": "One?", "doc_id": None, "chunk_id": None, "answerable": True, "annotator": "A", "status": "done"},
        {"query_id": "q2", "query_text": "Two?", "doc_id": None, "chunk_id": None, "answerable": True, "annotator": "A", "status": "done"},
        {"query_id": "q3", "query_text": "Three?", "doc_id": None, "chunk_id": None, "answerable": False, "annotator": "A", "status": "done"},
        {"query_id": "q1", "doc_id": "d1", "chunk_id": "c1", "revid": 1, "char_start": 0, "char_end": 10, "relevance_level": 1, "answerable": True, "annotator": "A", "status": "done"},
        {"query_id": "q2", "doc_id": "d2", "chunk_id": "c2", "revid": 2, "char_start": 0, "char_end": 10, "relevance_level": 1, "answerable": True, "annotator": "curator", "curator_quote": "curator evidence", "outside_pool": True, "status": "done"},
    ])
    write_jsonl(complex_qrels, [
        {"query_id": "c1", "query_text": "Complex?", "doc_id": None, "chunk_id": None, "answerable": True, "annotator": "A", "status": "done"},
    ])
    result = materialize(
        root=root,
        out_dir=root / "out",
        core_qrels=core,
        core_queries=queries,
        complex_qrels=complex_qrels,
        complex_queries=complex_queries,
        complex_curator=root / "missing-curator.json",
        snapshot=snapshot,
    )

    core_aug = load_gold(root / "out/test-core.jsonl")
    core_pool = load_gold(root / "out/test-core-pool.jsonl")
    assert [(g.query_id, g.answerable, len(g.gold)) for g in core_aug] == [("q1", True, 1), ("q2", True, 1), ("q3", False, 0)]
    assert {g.query_id: len(g.gold) for g in core_pool} == {"q1": 1, "q2": 0, "q3": 0}
    assert result["datasets"]["core-pool"]["counts"]["skipped"] == 1
    assert result["datasets"]["core-augmented"]["counts"]["answerable"] == 2
    assert result["lock"]["status"] == "provisional"
    assert result["lock"]["authorized"] is False
    assert verify_lock(root / "out/test.lock.json", root=root) == []


def test_discrepancies_are_reported_not_corrected(tmp_path: Path) -> None:
    root = tmp_path
    snapshot = write_snapshot(root)
    queries = root / "q.csv"
    write_queries(queries, [("q1", "One?")])
    core = root / "core.jsonl"
    write_jsonl(core, [
        {"query_id": "q1", "query_text": "One?", "doc_id": None, "chunk_id": None, "answerable": True, "annotator": "A", "status": "done"},
        {"query_id": "q1", "doc_id": "d1", "chunk_id": "c1", "revid": 999, "char_start": 0, "char_end": 10, "relevance_level": 1, "answerable": True, "annotator": "A", "status": "done"},
    ])
    complex_qrels = root / "complex.jsonl"
    write_jsonl(complex_qrels, [{"query_id": "q1", "query_text": "One?", "doc_id": None, "chunk_id": None, "answerable": False, "annotator": "A", "status": "done"}])
    result = materialize(
        root=root,
        out_dir=root / "out",
        core_qrels=core,
        core_queries=queries,
        complex_qrels=complex_qrels,
        complex_queries=queries,
        complex_curator=root / "missing.json",
        snapshot=snapshot,
    )
    problems = result["datasets"]["core-augmented"]["problems"]
    assert any(problem.get("reason") == "revid tidak cocok" for problem in problems)
