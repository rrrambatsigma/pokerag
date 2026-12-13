#!/usr/bin/env python3
"""Build the 100-query Core Golden QA task file.

The 85 answerable tasks are reused from ``test.json`` unchanged. The 15
unanswerable core queries are added with an empty or partial evidence set, a
canonical abstention draft, and a private corpus check so annotators do not have
to prove absence from an empty pool.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "artifacts/answers/test.json"
QRELS = ROOT / "artifacts/answers/qrels-merged.jsonl"
ADDENDUM = ROOT / "artifacts/answers/qrels-curator-addendum.jsonl"
QUERIES = ROOT.parent / "pokerag-annotator/data/queries.csv"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
OUT = ROOT / "artifacts/answers/core-golden-qa.json"
PUBLIC = ROOT.parent / "pokerag-annotator/public/data/answers/core-golden-qa.json"

ABSTAIN = "Not enough evidence in the corpus."


def main() -> int:
    old = json.loads(TEST.read_text(encoding="utf-8"))
    old_tasks = {task["query_id"]: task for task in old["tasks"]}
    queries = {row["query_id"]: row for row in csv.DictReader(QUERIES.open(encoding="utf-8", newline=""))}
    qrels = [json.loads(line) for line in QRELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    addendum_keys = {
        (row["query_id"], row["chunk_id"])
        for row in (json.loads(line) for line in ADDENDUM.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    docs = {
        row["doc_id"]: row["title"]
        for row in pq.read_table(SNAPSHOT / "documents.parquet", columns=["doc_id", "title"]).to_pylist()
    }
    title_to_doc = {title.replace(" (Pokémon)", ""): doc_id for doc_id, title in docs.items()}
    chunks = pq.read_table(SNAPSHOT / "chunks/heading.parquet").to_pylist()

    evidence_by_query: dict[str, list[dict]] = {}
    for row in qrels:
        if row.get("chunk_id") and row.get("relevance_level") in (1, 2):
            evidence_by_query.setdefault(row["query_id"], []).append(row)

    tasks = []
    for query_id in sorted(queries):
        query = queries[query_id]
        if query_id in old_tasks:
            task = dict(old_tasks[query_id])
            task["dataset"] = "core"
            task["expected_answerability"] = "answerable"
            task["answerability_reason"] = "Adjudicated qrels contain level 1 or 2 evidence."
            task["evidence"] = [
                {**item, "source": "curator" if (query_id, item["chunk_id"]) in addendum_keys else "pool"}
                for item in task["evidence"]
            ]
            task["curator_review_required"] = any(
                (query_id, item["chunk_id"]) in addendum_keys for item in task["evidence"]
            )
            tasks.append(task)
            continue

        if query["slice"] != "unanswerable":
            raise SystemExit(f"{query_id}: query tanpa task dan bukan slice unanswerable")

        entity = query["entity"].strip()
        doc_id = title_to_doc.get(entity)
        mentions = [
            chunk["chunk_id"]
            for chunk in chunks
            if entity.casefold() in chunk["text"].casefold()
        ]
        evidence = [
            {
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "title": docs.get(row["doc_id"], row["doc_id"]),
                "heading": json.loads(next(chunk for chunk in chunks if chunk["chunk_id"] == row["chunk_id"])["heading_path"]),
                "level": row["relevance_level"],
                "text": next(chunk for chunk in chunks if chunk["chunk_id"] == row["chunk_id"])["text"],
                "source": "curator" if (query_id, row["chunk_id"]) in addendum_keys else "pool",
            }
            for row in evidence_by_query.get(query_id, [])
        ]
        if doc_id:
            corpus_note = f"Frozen corpus has a page for {entity}."
        elif mentions:
            corpus_note = (
                f"Frozen corpus has no page for {entity}; {len(mentions)} chunk(s) mention the name, "
                "but none states the requested fact as a complete answer."
            )
        else:
            corpus_note = f"Frozen corpus has no page and no chunk mentioning {entity}."
        tasks.append(
            {
                "task_id": f"gold-{query_id}",
                "query_id": query_id,
                "question": query["text"],
                "slice": "unanswerable",
                "dataset": "core",
                "expected_answerability": "unanswerable",
                "answerability_reason": corpus_note,
                "corpus_check": {
                    "entity": entity,
                    "document_present": bool(doc_id),
                    "chunks_mentioning_entity": len(mentions),
                    "requested_fact": query.get("note", ""),
                    "note": corpus_note,
                },
                "draft": ABSTAIN,
                "evidence": evidence,
                "curator_review_required": any(
                    (query_id, item["chunk_id"]) in addendum_keys for item in evidence
                ),
            }
        )

    if len(tasks) != 100:
        raise SystemExit(f"task bukan 100: {len(tasks)}")
    payload = {
        "kind": "test",
        "version": "2",
        "dataset": "core",
        "qrels_sha256": old.get("qrels_sha256"),
        "tasks": tasks,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"tasks: {len(tasks)}")
    print(f"answerable: {sum(1 for task in tasks if task['expected_answerability'] == 'answerable')}")
    print(f"unanswerable: {sum(1 for task in tasks if task['expected_answerability'] == 'unanswerable')}")
    print(f"curator review tasks: {sum(1 for task in tasks if task['curator_review_required'])}")
    print(f"tulis {OUT}")
    print(f"tulis {PUBLIC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
