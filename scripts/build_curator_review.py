#!/usr/bin/env python3
"""Build a scoped, blind review pool for the 17 curator-added passages.

This is separate from the Core Qrels pool and from Golden QA acceptance. Two
annotators can review only the curator evidence, with their own progress key and
export name, without redoing the 2.040 original passage labels.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
ADDENDUM = ROOT / "artifacts/answers/qrels-curator-addendum.jsonl"
QUERIES = ROOT.parent / "pokerag-annotator/data/queries.csv"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
OUT = ROOT.parent / "pokerag-annotator/public/data/curator-review.json"


def main() -> int:
    rows = [json.loads(line) for line in ADDENDUM.read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = {row["query_id"]: row for row in csv.DictReader(QUERIES.open(encoding="utf-8", newline=""))}
    docs = {
        row["doc_id"]: row["title"]
        for row in pq.read_table(SNAPSHOT / "documents.parquet", columns=["doc_id", "title"]).to_pylist()
    }
    chunks = {
        row["chunk_id"]: row
        for row in pq.read_table(
            SNAPSHOT / "chunks/heading.parquet",
            columns=["chunk_id", "doc_id", "revid", "char_start", "char_end", "heading_path", "text"],
        ).to_pylist()
    }

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        chunk = chunks[row["chunk_id"]]
        grouped.setdefault(row["query_id"], []).append(
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "doc_title": docs[chunk["doc_id"]],
                "revid": chunk["revid"],
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
                "heading": json.loads(chunk["heading_path"]),
                "text": chunk["text"],
            }
        )

    queries_payload = [
        {
            "query_id": query_id,
            "query": queries[query_id]["text"],
            "chunks": sorted(items, key=lambda item: item["chunk_id"]),
        }
        for query_id, items in sorted(grouped.items())
    ]
    digest = hashlib.sha256(
        json.dumps(queries_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload = {
        "format": "pool-v1",
        "dataset": "core-curator",
        "pool_sha256": digest,
        "source_sha256": digest,
        "depth": 1,
        "annotation_rule": "v3",
        "n_queries": len(grouped),
        "n_passages": sum(len(items) for items in grouped.values()),
        "queries": queries_payload,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"queries: {payload['n_queries']} · passages: {payload['n_passages']}")
    print(f"tulis {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
