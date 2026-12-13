#!/usr/bin/env python3
"""Audit the frozen Core qrels and write derived, provenance-preserving views.

Original human-adjudicated rows are never modified. The script produces:

- ``qrels-normalized.jsonl``: query-level answerability copied to passage rows.
- ``qrels-pool-only.jsonl``: rows offered by the original retrieval pool.
- ``qrels-augmented.jsonl``: pool rows plus curator addendum, normalized.
- ``core-qrels-audit.json`` / ``docs/annotation/core-qrels-audit.md``.

Run with ``uv run python scripts/audit_core_qrels.py``.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
QRELS = ROOT / "artifacts/answers/qrels-adjudicated.jsonl"
ADDENDUM = ROOT / "artifacts/answers/qrels-curator-addendum.jsonl"
MERGED = ROOT / "artifacts/answers/qrels-merged.jsonl"
TEST = ROOT / "artifacts/answers/test.json"
QUERIES = ROOT.parent / "pokerag-annotator/data/queries.csv"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
OUT_JSON = ROOT / "artifacts/answers/core-qrels-audit.json"
OUT_MD = ROOT / "docs/annotation/core-qrels-audit.md"

NORMALIZED = ROOT / "artifacts/answers/qrels-normalized.jsonl"
POOL_ONLY = ROOT / "artifacts/answers/qrels-pool-only.jsonl"
AUGMENTED = ROOT / "artifacts/answers/qrels-augmented.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    qrels = read_jsonl(MERGED)
    addendum = read_jsonl(ADDENDUM)
    test = json.loads(TEST.read_text(encoding="utf-8"))
    queries = {row["query_id"]: row for row in csv.DictReader(QUERIES.open(encoding="utf-8", newline=""))}
    docs = {
        row["doc_id"]: row["title"]
        for row in pq.read_table(SNAPSHOT / "documents.parquet", columns=["doc_id", "title"]).to_pylist()
    }
    name_to_doc = {title.replace(" (Pokémon)", ""): doc_id for doc_id, title in docs.items()}
    chunks = {
        row["chunk_id"]: row
        for row in pq.read_table(
            SNAPSHOT / "chunks/heading.parquet",
            columns=["chunk_id", "doc_id", "revid", "char_start", "char_end", "heading_path", "text"],
        ).to_pylist()
    }

    summaries = {row["query_id"]: row for row in qrels if not row.get("chunk_id")}
    passages: dict[str, list[dict]] = defaultdict(list)
    for row in qrels:
        if row.get("chunk_id"):
            passages[row["query_id"]].append(row)

    # --- identity and integrity -------------------------------------------------
    duplicate_keys = len(
        [(row["query_id"], row["chunk_id"]) for row in qrels if row.get("chunk_id")]
    ) - len({(row["query_id"], row["chunk_id"]) for row in qrels if row.get("chunk_id")})
    missing_chunks = [row["chunk_id"] for row in qrels if row.get("chunk_id") and row["chunk_id"] not in chunks]
    bad_doc = [row["qrels_id"] for row in qrels if row.get("chunk_id") and chunks[row["chunk_id"]]["doc_id"] != row["doc_id"]]
    bad_revid = [row["qrels_id"] for row in qrels if row.get("chunk_id") and chunks[row["chunk_id"]]["revid"] != row["revid"]]
    bad_offsets = [
        row["qrels_id"]
        for row in qrels
        if row.get("chunk_id")
        and (chunks[row["chunk_id"]]["char_start"] != row["char_start"] or chunks[row["chunk_id"]]["char_end"] != row["char_end"])
    ]
    text_mismatch = [
        query_id for query_id, row in summaries.items() if row["query_text"] != queries[query_id]["text"]
    ]
    pool_hashes = {row.get("pool_sha256") for row in qrels}

    # --- answerability consistency ---------------------------------------------
    mixed: list[dict] = []
    for query_id, summary in summaries.items():
        rows = passages[query_id]
        passage_flags = Counter(row["answerable"] for row in rows)
        if len(passage_flags) > 1 or (summary["answerable"] and passage_flags.get(False)):
            mixed.append(
                {
                    "query_id": query_id,
                    "summary_answerable": summary["answerable"],
                    "passage_true": passage_flags.get(True, 0),
                    "passage_false": passage_flags.get(False, 0),
                }
            )

    # --- q0097 ----------------------------------------------------------------
    q0097 = {
        "summary": summaries["q0097"],
        "relevant": [
            {
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "title": docs.get(row["doc_id"]),
                "level": row["relevance_level"],
                "answerable": row["answerable"],
                "text": chunks[row["chunk_id"]]["text"],
            }
            for row in passages["q0097"]
            if row["relevance_level"] in (1, 2)
        ],
    }

    # --- multi-hop evidence coverage -------------------------------------------
    multi_gap: list[dict] = []
    multi_states = Counter()
    multi_levels: Counter = Counter()
    multi_answerable = 0
    for query_id, query in queries.items():
        if query["slice"] != "multi_hop":
            continue
        entities = [item.strip() for item in query["entity"].split(";") if item.strip()]
        relevant = [row for row in passages[query_id] if row["relevance_level"] in (1, 2)]
        covered = {row["doc_id"] for row in relevant}
        missing = [entity for entity in entities if name_to_doc.get(entity) not in covered]
        doc_count = len(covered)
        multi_states["zero" if doc_count == 0 else "one" if doc_count == 1 else "two_or_more"] += 1
        if summaries[query_id]["answerable"]:
            multi_answerable += 1
        for row in relevant:
            multi_levels[row["relevance_level"]] += 1
        if missing:
            multi_gap.append({"query_id": query_id, "missing": missing})

    # --- Golden QA tasks versus qrels -----------------------------------------
    task_evidence_gaps: list[dict] = []
    for task in test["tasks"]:
        by_chunk = {row["chunk_id"]: row for row in passages[task["query_id"]]}
        bad = []
        for evidence in task["evidence"]:
            row = by_chunk.get(evidence["chunk_id"])
            if row is None:
                bad.append((evidence["chunk_id"], "absent"))
            elif row["relevance_level"] > 2 or row["relevance_level"] < 1:
                bad.append((evidence["chunk_id"], f"level {row['relevance_level']}"))
            elif evidence["level"] != row["relevance_level"]:
                bad.append((evidence["chunk_id"], f"task {evidence['level']} qrels {row['relevance_level']}"))
        if bad:
            task_evidence_gaps.append({"query_id": task["query_id"], "problems": bad})

    # --- derived views --------------------------------------------------------
    normalized: list[dict] = []
    for row in qrels:
        updated = dict(row)
        if row.get("chunk_id"):
            updated["answerable"] = summaries[row["query_id"]]["answerable"]
            if updated["answerable"] != row["answerable"]:
                updated["answerable_source"] = "query_summary"
                updated["answerable_original"] = row["answerable"]
        normalized.append(updated)

    pool_only = [row for row in normalized if not row.get("outside_pool") and row.get("annotator") != "curator"]
    augmented = normalized

    answerability_changed = sum(1 for row in normalized if row.get("answerable_source") == "query_summary")

    write_jsonl(NORMALIZED, normalized)
    write_jsonl(POOL_ONLY, pool_only)
    write_jsonl(AUGMENTED, augmented)

    status_counts = Counter(row["answerable"] for row in summaries.values())
    level_counts = Counter(row["relevance_level"] for row in qrels if row.get("chunk_id"))
    addendum_outside = sum(1 for row in addendum if row.get("outside_pool"))

    report = {
        "rows_total": len(qrels),
        "rows_original": len(qrels) - len(addendum),
        "rows_addendum": len(addendum),
        "query_summaries": len(summaries),
        "duplicate_keys": duplicate_keys,
        "missing_chunks": len(missing_chunks),
        "doc_id_mismatch": len(bad_doc),
        "revid_mismatch": len(bad_revid),
        "offset_mismatch": len(bad_offsets),
        "query_text_mismatch": text_mismatch,
        "pool_hashes": sorted(pool_hashes),
        "answerable_summary": dict(status_counts),
        "level_counts": dict(level_counts),
        "mixed_answerable_queries": mixed,
        "mixed_answerable_count": len(mixed),
        "answerability_rows_changed": answerability_changed,
        "q0097": q0097,
        "multi_hop_states": dict(multi_states),
        "multi_hop_levels": dict(multi_levels),
        "multi_hop_answerable": multi_answerable,
        "multi_hop_gaps": multi_gap,
        "golden_qa_tasks": len(test["tasks"]),
        "golden_qa_evidence_gaps": task_evidence_gaps,
        "addendum_outside_pool": addendum_outside,
        "derived_views": {
            "pool_only_rows": len(pool_only),
            "augmented_rows": len(augmented),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    lines = [
        "# Audit Core Qrels",
        "",
        "Dibuat oleh `scripts/audit_core_qrels.py`. Artefak asli tidak diubah.",
        "",
        "## Ringkasan",
        "",
        "| Item | Nilai |",
        "|---|---:|",
        f"| Baris qrels gabungan | {len(qrels)} |",
        f"| Baris asli adjudikasi | {len(qrels) - len(addendum)} |",
        f"| Baris addendum kurator | {len(addendum)} |",
        f"| Query summary | {len(summaries)} |",
        f"| Duplikat (query, chunk) | {duplicate_keys} |",
        f"| Chunk hilang dari snapshot | {len(missing_chunks)} |",
        f"| Doc ID tidak cocok | {len(bad_doc)} |",
        f"| Revid tidak cocok | {len(bad_revid)} |",
        f"| Offset tidak cocok | {len(bad_offsets)} |",
        f"| Query text tidak cocok | {len(text_mismatch)} |",
        f"| Pool hash unik | {len(pool_hashes)} |",
        f"| Answerable / unanswerable | {status_counts.get(True, 0)} / {status_counts.get(False, 0)} |",
        f"| Level 0 / 1 / 2 | {level_counts.get(0, 0)} / {level_counts.get(1, 0)} / {level_counts.get(2, 0)} |",
        "",
        "## Parser",
        "",
        "`read_export` kini memprioritaskan `relevance_level`, lalu `relevance`.",
        "Level 0 tidak masuk gold document, dan query summary menentukan",
        "answerability. Sebelum perbaikan, semua baris ber-`doc_id` dianggap",
        "relevan sehingga 1.844 passage level 0 bisa masuk gold.",
        "",
        "## Answerability passage versus summary",
        "",
        f"Ada {len(mixed)} query dengan flag passage yang tidak seragam atau bertentangan",
        "dengan summary. Ini metadata lama, bukan bukti bahwa passage-nya salah.",
        "",
        "| Query | Summary | Passage true | Passage false |",
        "|---|---:|---:|---:|",
    ]
    for item in mixed:
        lines.append(
            f"| {item['query_id']} | {item['summary_answerable']} | {item['passage_true']} | {item['passage_false']} |"
        )
    lines += [
        "",
        "Tindakan: `qrels-normalized.jsonl` menyalin answerability summary ke setiap",
        "baris passage. Nilai asli disimpan di `answerable_original` bila berubah.",
        f"Baris yang berubah: {answerability_changed}.",
        "",
        "## q0097",
        "",
        f"Summary answerable: `{q0097['summary']['answerable']}`. Passage level 1:",
        "",
    ]
    for item in q0097["relevant"]:
        lines.append(f"- `{item['chunk_id']}` {item['title']} level {item['level']}: {item['text'][:220]}")
    lines += [
        "",
        "Passage ini menyebut Garchomp hanya sebagai pembanding, bukan menyatakan tipenya.",
        "Level 1 dipertahankan; query tetap unanswerable.",
        "",
        "## Multi-hop",
        "",
        f"Status dokumen relevan: `{dict(multi_states)}`. Gap entitas: {len(multi_gap)}.",
        f"Level multi-hop: `{dict(multi_levels)}`. Query answerable: {multi_answerable} dari 25.",
        "",
        "## Golden QA",
        "",
        f"Task: {len(test['tasks'])}. Task dengan evidence yang tidak cocok dengan qrels: {len(task_evidence_gaps)}.",
        "",
        "## View turunan",
        "",
        f"- `qrels-pool-only.jsonl`: {len(pool_only)} baris, tanpa `outside_pool` dan curator.",
        f"- `qrels-normalized.jsonl`: {len(normalized)} baris, answerability diselaraskan.",
        f"- `qrels-augmented.jsonl`: {len(augmented)} baris, termasuk addendum.",
        "",
    ]
    if task_evidence_gaps:
        lines.append("### Gap Golden QA")
        lines.append("")
        for item in task_evidence_gaps:
            lines.append(f"- {item['query_id']}: {item['problems']}")
        lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"rows={len(qrels)} mixed={len(mixed)} multi_gap={len(multi_gap)} qa_gaps={len(task_evidence_gaps)}")
    print(f"tulis {OUT_JSON.relative_to(ROOT)}")
    print(f"tulis {OUT_MD.relative_to(ROOT)}")
    print(f"tulis {NORMALIZED.relative_to(ROOT)}")
    print(f"tulis {POOL_ONLY.relative_to(ROOT)}")
    print(f"tulis {AUGMENTED.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
