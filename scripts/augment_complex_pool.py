#!/usr/bin/env python3
"""Add validated-but-unretrieved evidence to the complex annotation pool.

The retrieval pool is built first by ``pokerag-eval pool``. Some corpus-validated
supporting chunks may not be in the top-10 of any method. Those chunks are added
as curator candidates so annotators can judge them, but the annotator payload
must not reveal which passages came from retrieval and which were added.

Outputs:
- ``pool-only.jsonl``          retrieval pool, unchanged
- ``pool-augmented.jsonl``     blind union, re-shuffled
- ``pool-sources-augmented.jsonl`` provenance, internal only
- ``curator-additions.json``   which chunks were added and why
- ``manifest-augmented.json``  counts and hashes
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "artifacts/complex/pool"
MANIFEST = ROOT / "artifacts/complex/manifest.jsonl"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
PUBLIC = ROOT.parent / "pokerag-annotator/public/data/complex-pool.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    pool = read_jsonl(POOL_DIR / "pool.jsonl")
    sources = {row["query_id"]: row for row in read_jsonl(POOL_DIR / "pool_sources.jsonl")}
    manifest = {row["query_id"]: row for row in read_jsonl(MANIFEST)}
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

    additions: list[dict] = []
    augmented: list[dict] = []
    augmented_sources: list[dict] = []

    for row in pool:
        query_id = row["query_id"]
        existing = {chunk["chunk_id"] for chunk in row["chunks"]}
        added_here = []
        for evidence in manifest[query_id]["candidate_supporting_evidence"]:
            chunk_id = evidence["chunk_id"]
            if chunk_id in existing:
                continue
            chunk = chunks[chunk_id]
            added_here.append(chunk_id)
            additions.append(
                {
                    "query_id": query_id,
                    "chunk_id": chunk_id,
                    "doc_id": chunk["doc_id"],
                    "title": docs[chunk["doc_id"]],
                    "reason": "corpus-validated supporting evidence not in any top-10 retrieval list",
                }
            )

        merged = [
            {**chunk, "doc_title": docs[chunk["doc_id"]]} for chunk in row["chunks"]
        ]
        for chunk_id in added_here:
            chunk = chunks[chunk_id]
            merged.append(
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

        # Re-shuffle so curator additions are not identifiable by position.
        identifiers = sorted(chunk["chunk_id"] for chunk in merged)
        random.Random(int(hashlib.sha256(f"7|{query_id}".encode()).hexdigest()[:16], 16)).shuffle(identifiers)
        by_id = {chunk["chunk_id"]: chunk for chunk in merged}
        ordered = [by_id[chunk_id] for chunk_id in identifiers]
        augmented.append({"query_id": query_id, "query": row["query"], "chunks": ordered})

        source = dict(sources[query_id])
        source["sources"] = dict(source["sources"])
        for chunk_id in added_here:
            source["sources"][chunk_id] = {
                "methods": [],
                "ranks": {},
                "curator_candidate": True,
            }
        augmented_sources.append(source)

    if sum(len(row["chunks"]) for row in augmented) != sum(len(row["chunks"]) for row in pool) + len(additions):
        raise SystemExit("jumlah passage augmented tidak cocok")

    availability = []
    for row in pool:
        query_id = row["query_id"]
        required = [item["chunk_id"] for item in manifest[query_id]["candidate_supporting_evidence"]]
        pooled = [chunk_id for chunk_id in required if chunk_id in {chunk["chunk_id"] for chunk in row["chunks"]}]
        added = [chunk_id for chunk_id in required if chunk_id not in set(pooled)]
        availability.append(
            {
                "query_id": query_id,
                "answerability": manifest[query_id]["expected_answerability"],
                "required_evidence": len(required),
                "in_retrieval_pool": len(pooled),
                "curator_added": len(added),
                "added_chunk_ids": added,
            }
        )
    (POOL_DIR / "evidence-availability.json").write_text(
        json.dumps({"queries": availability}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    write_jsonl(POOL_DIR / "pool-only.jsonl", pool)
    write_jsonl(POOL_DIR / "pool-augmented.jsonl", augmented)
    write_jsonl(POOL_DIR / "pool-sources-augmented.jsonl", augmented_sources)
    (POOL_DIR / "curator-additions.json").write_text(
        json.dumps({"additions": additions, "n_additions": len(additions)}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    pool_bytes = (POOL_DIR / "pool-only.jsonl").read_bytes()
    augmented_bytes = (POOL_DIR / "pool-augmented.jsonl").read_bytes()
    sources_bytes = (POOL_DIR / "pool-sources-augmented.jsonl").read_bytes()
    payload = {
        "format": "pool-v1",
        "depth": 10,
        "seed": 7,
        "n_queries": len(augmented),
        "n_passages_pool_only": sum(len(row["chunks"]) for row in pool),
        "n_passages_augmented": sum(len(row["chunks"]) for row in augmented),
        "n_curator_additions": len(additions),
        "pool_only_sha256": sha256_bytes(pool_bytes),
        "augmented_sha256": sha256_bytes(augmented_bytes),
        "sources_sha256": sha256_bytes(sources_bytes),
    }
    (POOL_DIR / "manifest-augmented.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    # Blind payload for the annotator application. No methods, ranks, expected
    # labels, or answerability metadata.
    public_payload = {
        "format": "pool-v1",
        "dataset": "complex",
        "pool_sha256": payload["augmented_sha256"],
        "depth": 10,
        "annotation_rule": "v3",
        "n_queries": len(augmented),
        "n_passages": payload["n_passages_augmented"],
        "source_sha256": payload["augmented_sha256"],
        "queries": augmented,
    }
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC.write_text(
        json.dumps(public_payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    print(f"pool-only passages: {payload['n_passages_pool_only']}")
    print(f"curator additions: {len(additions)}")
    print(f"augmented passages: {payload['n_passages_augmented']}")
    print(f"tulis {PUBLIC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
