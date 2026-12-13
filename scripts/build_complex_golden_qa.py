#!/usr/bin/env python3
"""Build the 20-query Complex Golden QA task file.

Evidence comes from the adjudicated Complex Qrels: passages labelled 1 or 2 are
positive evidence. Passage text is read from the frozen corpus and checked
against the frozen augmented pool, so the payload never carries unverified text.

Draft answers and answerability metadata come from
``artifacts/complex/manifest.jsonl``. Drafts are reference only: the script
checks entity and numeric grounding against adjudicated evidence and reports
anything it cannot ground, but it does not promote a draft to gold.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
QRELS = ROOT / "artifacts/complex/qrels-adjudicated.jsonl"
QRELS_MANIFEST = ROOT / "artifacts/complex/qrels-manifest.json"
POOL = ROOT / "artifacts/complex/pool/pool-augmented.jsonl"
POOL_MANIFEST = ROOT / "artifacts/complex/pool/manifest-augmented.json"
CURATOR = ROOT / "artifacts/complex/pool/curator-additions.json"
MANIFEST = ROOT / "artifacts/complex/manifest.jsonl"
QUERIES = ROOT.parent / "pokerag-annotator/data/complex-queries.csv"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
OUT = ROOT / "artifacts/answers/complex-golden-qa.json"
PUBLIC = ROOT.parent / "pokerag-annotator/public/data/answers/complex-golden-qa.json"
VALIDATION = ROOT / "artifacts/answers/complex-golden-qa-validation.json"

ABSTAIN = "Not enough evidence in the corpus."
EXPECTED_TASKS = 20
EXPECTED_PASSAGES = 420
EXPECTED_LEVELS = {0: 309, 1: 73, 2: 38}
EXPECTED_ANSWERABLE = 17
EXPECTED_UNANSWERABLE = 3
MIN_LEVEL = 1


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalise(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%]+", " ", folded)).strip()


def numbers_in(value: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)?%?", value)


def number_variants(token: str) -> set[str]:
    plain = token.replace(",", ".")
    variants = {plain, plain.rstrip("%")}
    if "." in plain:
        variants.add(plain.rstrip("0").rstrip("."))
    return {item for item in variants if item}


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, name: str, ok: bool, detail) -> None:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})

    def require(self, name: str, ok: bool, detail) -> None:
        self.add(name, ok, detail)
        if not ok:
            raise SystemExit(f"validasi gagal: {name}: {detail}")

    @property
    def ok(self) -> bool:
        return all(check["ok"] for check in self.checks)


def load_inputs(report: Report) -> dict:
    qrels_manifest = json.loads(QRELS_MANIFEST.read_text(encoding="utf-8"))
    pool_manifest = json.loads(POOL_MANIFEST.read_text(encoding="utf-8"))

    qrels_sha = sha256_file(QRELS)
    report.require(
        "qrels artifact utuh",
        qrels_sha == qrels_manifest["sha256"],
        f"sha256 {qrels_sha[:12]} vs manifest {qrels_manifest['sha256'][:12]}",
    )

    qrels = read_jsonl(QRELS)
    pool = read_jsonl(POOL)
    pool_sha = sha256_file(POOL)
    report.require(
        "pool hash cocok dengan manifest",
        pool_sha == pool_manifest["augmented_sha256"] == qrels_manifest["pool_sha256"],
        pool_sha[:12],
    )

    pool_rows = {row["query_id"]: row for row in pool}
    pool_chunks = {
        (row["query_id"], chunk["chunk_id"]): chunk
        for row in pool
        for chunk in row["chunks"]
    }
    documents = {
        row["doc_id"]: row["title"]
        for row in pq.read_table(SNAPSHOT / "documents.parquet", columns=["doc_id", "title"]).to_pylist()
    }
    chunks = {
        row["chunk_id"]: row
        for row in pq.read_table(SNAPSHOT / "chunks/heading.parquet").to_pylist()
    }
    queries = {row["query_id"]: row for row in csv.DictReader(QUERIES.open(encoding="utf-8", newline=""))}
    manifest = {row["query_id"]: row for row in read_jsonl(MANIFEST)}
    curator = {
        (item["query_id"], item["chunk_id"])
        for item in json.loads(CURATOR.read_text(encoding="utf-8"))["additions"]
    }

    return {
        "qrels": qrels,
        "qrels_manifest": qrels_manifest,
        "qrels_sha": qrels_sha,
        "pool": pool,
        "pool_rows": pool_rows,
        "pool_chunks": pool_chunks,
        "pool_sha": pool_sha,
        "documents": documents,
        "chunks": chunks,
        "queries": queries,
        "manifest": manifest,
        "curator": curator,
    }


def validate(data: dict, report: Report) -> None:
    qrels = data["qrels"]
    queries = data["queries"]
    manifest = data["manifest"]
    pool_chunks = data["pool_chunks"]
    chunks = data["chunks"]
    documents = data["documents"]

    query_rows = [row for row in qrels if not row["chunk_id"]]
    passage_rows = [row for row in qrels if row["chunk_id"]]

    report.require(
        "jumlah query dan passage",
        len(query_rows) == EXPECTED_TASKS and len(passage_rows) == EXPECTED_PASSAGES,
        f"{len(query_rows)} query, {len(passage_rows)} passage",
    )
    report.require(
        "tidak ada duplikat (query_id, chunk_id)",
        len({(row["query_id"], row["chunk_id"]) for row in passage_rows}) == len(passage_rows),
        len(passage_rows),
    )
    report.require(
        "semua baris selesai",
        all(row["status"] == "done" for row in qrels),
        sorted({row["status"] for row in qrels}),
    )
    report.require(
        "skema dan aturan anotasi",
        all(row["schema_version"] == "3.0" for row in qrels)
        and all(row["annotation_rule"] == "v3" for row in qrels),
        "schema 3.0 / rule v3",
    )
    report.require(
        "satu pool hash di semua baris",
        len({row["pool_sha256"] for row in qrels}) == 1,
        sorted({row["pool_sha256"] for row in qrels}),
    )
    report.require(
        "tidak ada passage luar pool",
        all(row["outside_pool"] is False for row in qrels),
        sum(1 for row in qrels if row["outside_pool"]),
    )
    report.require(
        "tidak ada flag atau unresolved",
        all(row.get("evidence_flag") is None for row in qrels)
        and all(row.get("evidence_note") is None for row in qrels),
        "flag dan note kosong",
    )
    report.require(
        "query cocok dengan complex-queries.csv",
        {row["query_id"] for row in query_rows} == set(queries)
        and all(row["query_text"] == queries[row["query_id"]]["text"] for row in query_rows),
        f"{len(queries)} query",
    )

    levels = collections.Counter(row["relevance_level"] for row in passage_rows)
    report.require(
        "distribusi level 0/1/2",
        dict(levels) == EXPECTED_LEVELS,
        dict(sorted(levels.items())),
    )

    answerable = sum(1 for row in query_rows if row["answerable"])
    report.require(
        "answerability 17/3",
        answerable == EXPECTED_ANSWERABLE and (len(query_rows) - answerable) == EXPECTED_UNANSWERABLE,
        f"{answerable} answerable, {len(query_rows) - answerable} unanswerable",
    )
    report.require(
        "sufisiensi konsisten dengan answerable",
        all((row["evidence_sufficiency"] == "sufficient") == row["answerable"] for row in query_rows),
        "sufficient/none sesuai",
    )
    report.require(
        "answerability cocok dengan manifest",
        all(
            (row["answerable"] is True) == (manifest[row["query_id"]]["expected_answerability"] == "answerable")
            for row in query_rows
        ),
        "20 query",
    )

    by_query = collections.defaultdict(dict)
    for row in passage_rows:
        by_query[row["query_id"]][row["chunk_id"]] = row

    missing_pool: list[str] = []
    missing_qrels: list[str] = []
    mismatched_meta: list[str] = []
    text_mismatch: list[str] = []
    for query_id, pool_row in data["pool_rows"].items():
        pool_ids = {chunk["chunk_id"] for chunk in pool_row["chunks"]}
        qrels_ids = set(by_query.get(query_id, {}))
        missing_qrels.extend(f"{query_id}/{chunk_id}" for chunk_id in sorted(pool_ids - qrels_ids))
        missing_pool.extend(f"{query_id}/{chunk_id}" for chunk_id in sorted(qrels_ids - pool_ids))
        for chunk_id in pool_ids & qrels_ids:
            chunk = pool_chunks[(query_id, chunk_id)]
            row = by_query[query_id][chunk_id]
            if any(
                row[field] != chunk[field]
                for field in ("doc_id", "revid", "char_start", "char_end")
            ):
                mismatched_meta.append(f"{query_id}/{chunk_id}")
            corpus = chunks.get(chunk_id)
            if corpus is None:
                missing_pool.append(f"{query_id}/{chunk_id} (tidak ada di corpus)")
                continue
            if corpus["text"] != chunk["text"]:
                text_mismatch.append(f"{query_id}/{chunk_id}")
            if corpus["doc_id"] != chunk["doc_id"] or corpus["revid"] != chunk["revid"]:
                mismatched_meta.append(f"{query_id}/{chunk_id} (corpus)")
            if documents.get(chunk["doc_id"]) != chunk.get("doc_title"):
                mismatched_meta.append(f"{query_id}/{chunk_id} (judul)")

    report.require("tidak ada passage qrels di luar pool", not missing_pool, missing_pool[:5])
    report.require("tidak ada passage pool tanpa qrels", not missing_qrels, missing_qrels[:5])
    report.require("metadata passage konsisten", not mismatched_meta, mismatched_meta[:5])
    report.require("teks pool identik dengan corpus", not text_mismatch, text_mismatch[:5])

    report.require(
        "evidence curator tercatat",
        len(data["curator"]) == 12,
        len(data["curator"]),
    )
    unresolved_curator = [
        f"{query_id}/{chunk_id}"
        for query_id, chunk_id in data["curator"]
        if by_query.get(query_id, {}).get(chunk_id, {}).get("relevance_level", 0) < MIN_LEVEL
    ]
    report.require("evidence curator berlabel positif", not unresolved_curator, unresolved_curator[:5])

    report.require(
        "manifest 20 query complex_test",
        len(manifest) == EXPECTED_TASKS
        and all(row["split"] == "complex_test" for row in manifest.values()),
        len(manifest),
    )
    corpus_sha = sha256_file(SNAPSHOT / "documents.parquet")
    report.require(
        "snapshot manifest cocok dengan corpus",
        all(row["snapshot_sha256"] == corpus_sha for row in manifest.values()),
        corpus_sha[:12],
    )

    empty_evidence = [
        query_id
        for query_id, row in manifest.items()
        if row["expected_answerability"] == "answerable"
        and not [item for item in by_query.get(query_id, {}).values() if item["relevance_level"] >= MIN_LEVEL]
    ]
    report.require("semua task answerable punya evidence", not empty_evidence, empty_evidence)


def validate_draft(task: dict, evidence: list[dict]) -> list[str]:
    warnings: list[str] = []
    draft = task["draft"]
    if task["expected_answerability"] == "unanswerable":
        if draft != ABSTAIN:
            warnings.append(f"{task['task_id']}: draft unanswerable bukan abstain kanonik")
        return warnings
    if not draft.strip():
        warnings.append(f"{task['task_id']}: draft kosong")
        return warnings

    haystack = normalise(
        " ".join(f"{item['title']} {item['text']}" for item in evidence)
    )
    for entity in task.get("entities", []):
        if normalise(entity) not in haystack:
            warnings.append(f"{task['task_id']}: entity {entity!r} tidak ada di evidence")
    for token in numbers_in(draft):
        if not any(normalise(variant) in haystack for variant in number_variants(token)):
            warnings.append(f"{task['task_id']}: angka {token!r} tidak ada di evidence")
    return warnings


def build_tasks(data: dict) -> tuple[list[dict], list[str]]:
    by_query: dict[str, list[dict]] = collections.defaultdict(list)
    for row in data["qrels"]:
        if row["chunk_id"] and row["relevance_level"] >= MIN_LEVEL:
            by_query[row["query_id"]].append(row)

    tasks: list[dict] = []
    warnings: list[str] = []
    for query_id in sorted(data["queries"], key=lambda value: int(value[1:])):
        query = data["queries"][query_id]
        source = data["manifest"][query_id]
        rows = sorted(
            by_query.get(query_id, []),
            key=lambda row: (-row["relevance_level"], documents_title(data, row), row["chunk_id"]),
        )
        evidence = []
        for row in rows:
            chunk = data["chunks"][row["chunk_id"]]
            evidence.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "title": data["documents"][row["doc_id"]],
                    "heading": json.loads(chunk["heading_path"]),
                    "level": row["relevance_level"],
                    "text": chunk["text"],
                    "source": "curator"
                    if (query_id, row["chunk_id"]) in data["curator"]
                    else "pool",
                }
            )

        answerable = source["expected_answerability"] == "answerable"
        task = {
            "task_id": f"gold-{query_id}",
            "query_id": query_id,
            "question": query["text"],
            "slice": query["slice"],
            "dataset": "complex",
            "category": source["category"],
            "reasoning_type": source["reasoning_type"],
            "expected_answerability": source["expected_answerability"],
            "answerability_reason": source["answerability_reason"],
            "draft": source["draft_reference_answer"],
            "entities": source["entities"],
            "evidence": evidence,
            "curator_review_required": any(item["source"] == "curator" for item in evidence),
        }
        if not answerable:
            entity = source["entities"][0]
            title_to_doc = {
                title.replace(" (Pokémon)", ""): doc_id
                for doc_id, title in data["documents"].items()
            }
            doc_id = title_to_doc.get(entity)
            mentions = [
                chunk["chunk_id"]
                for chunk in data["chunks"].values()
                if entity.casefold() in chunk["text"].casefold()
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
            task["corpus_check"] = {
                "entity": entity,
                "document_present": bool(doc_id),
                "chunks_mentioning_entity": len(mentions),
                "requested_fact": source["reasoning_type"],
                "note": corpus_note,
                "absence_hits": source["absence_hits"],
            }
            task["answerability_reason"] = source["answerability_reason"] or corpus_note

        warnings.extend(validate_draft(task, evidence))
        tasks.append(task)

    return tasks, warnings


def documents_title(data: dict, row: dict) -> str:
    return data["documents"].get(row["doc_id"], row["doc_id"])


def main() -> int:
    report = Report()
    data = load_inputs(report)
    validate(data, report)
    tasks, warnings = build_tasks(data)

    report.require("jumlah task golden qa", len(tasks) == EXPECTED_TASKS, len(tasks))
    evidence_items = sum(len(task["evidence"]) for task in tasks)
    evidence_levels = collections.Counter(
        item["level"] for task in tasks for item in task["evidence"]
    )
    curator_tasks = sum(1 for task in tasks if task["curator_review_required"])

    payload = {
        "kind": "test",
        "version": "1",
        "dataset": "complex",
        "qrels_sha256": data["qrels_sha"],
        "pool_sha256": data["pool_sha"],
        "tasks": tasks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    OUT.write_text(text, encoding="utf-8")
    PUBLIC.write_text(text, encoding="utf-8")

    validation = {
        "dataset": "complex",
        "ok": report.ok,
        "checks": report.checks,
        "counts": {
            "tasks": len(tasks),
            "answerable": sum(1 for task in tasks if task["expected_answerability"] == "answerable"),
            "unanswerable": sum(1 for task in tasks if task["expected_answerability"] == "unanswerable"),
            "evidence": evidence_items,
            "evidence_level_1": evidence_levels[1],
            "evidence_level_2": evidence_levels[2],
            "curator_tasks": curator_tasks,
        },
        "draft_warnings": warnings,
        "qrels_sha256": data["qrels_sha"],
        "pool_sha256": data["pool_sha"],
        "payload_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tasks_sha256": hashlib.sha256(
            json.dumps(tasks, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    VALIDATION.write_text(json.dumps(validation, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"tasks: {len(tasks)}")
    print(f"answerable: {validation['counts']['answerable']}")
    print(f"unanswerable: {validation['counts']['unanswerable']}")
    print(f"evidence: {evidence_items} (level 1: {evidence_levels[1]}, level 2: {evidence_levels[2]})")
    print(f"curator review tasks: {curator_tasks}")
    print(f"draft warnings: {len(warnings)}")
    for warning in warnings:
        print(f"  - {warning}")
    print(f"checks: {sum(1 for check in report.checks if check['ok'])}/{len(report.checks)}")
    print(f"tulis {OUT}")
    print(f"tulis {PUBLIC}")
    print(f"tulis {VALIDATION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
