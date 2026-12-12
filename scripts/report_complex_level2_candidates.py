#!/usr/bin/env python3
"""Report candidate level 2 -> 1 corrections in the adjudicated Complex Qrels.

A level 2 passage must answer the whole query on its own. For queries where the
benchmark manifest says a single passage is not sufficient, a level 2 passage
that only covers one side of the comparison cannot be sufficient.

This script never edits the qrels. It writes a review sheet for the adjudicator.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QRELS = ROOT / "artifacts/complex/qrels-adjudicated.jsonl"
MANIFEST = ROOT / "artifacts/complex/manifest.jsonl"
POOL = ROOT / "artifacts/complex/pool/pool-augmented.jsonl"
OUT = ROOT / "artifacts/complex/qrels-level2-review.md"

AUDIT_NAMED = {"c0001", "c0009", "c0012"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    qrels = read_jsonl(QRELS)
    manifest = {row["query_id"]: row for row in read_jsonl(MANIFEST)}
    pool = {
        (row["query_id"], chunk["chunk_id"]): chunk
        for row in read_jsonl(POOL)
        for chunk in row["chunks"]
    }
    qrels_sha = hashlib.sha256(QRELS.read_bytes()).hexdigest()

    candidates: dict[str, list[dict]] = collections.defaultdict(list)
    for row in qrels:
        if row["relevance_level"] != 2:
            continue
        source = manifest[row["query_id"]]
        if source["single_passage_sufficient"]:
            continue
        chunk = pool[(row["query_id"], row["chunk_id"])]
        haystack = f"{chunk['doc_title']} {chunk['text']}".casefold()
        covered = [entity for entity in source["entities"] if entity.casefold() in haystack]
        if len(covered) < len(source["entities"]):
            candidates[row["query_id"]].append(
                {
                    "chunk_id": row["chunk_id"],
                    "title": chunk["doc_title"],
                    "covered": covered,
                    "entities": source["entities"],
                    "question": source["question"],
                    "category": source["category"],
                    "audit": row["query_id"] in AUDIT_NAMED,
                }
            )

    total = sum(len(items) for items in candidates.values())
    lines = [
        "# Kandidat koreksi level 2 → 1 (Complex Qrels)",
        "",
        "Status: **usulan, belum diterapkan**. Qrels asli tidak diubah.",
        "",
        f"- Qrels: `artifacts/complex/qrels-adjudicated.jsonl` (sha256 `{qrels_sha}`)",
        f"- Kandidat: {total} passage pada {len(candidates)} query",
        "- Dasar aturan: level 2 berarti satu passage sendiri cukup menjawab seluruh pertanyaan.",
        "",
        "## Aturan deteksi",
        "",
        "Kandidat adalah passage level 2 pada query yang di manifest bertanda",
        "`single_passage_sufficient: false`, tetapi passage itu hanya menyebut sebagian",
        "entity yang dibandingkan. Artinya passage tersebut baru menjawab satu sisi.",
        "",
        "Tiga query yang disebut audit sebelumnya (c0001, c0009, c0012) ditandai di kolom",
        "Sumber. Sisanya temuan audit otomatis dengan aturan yang sama.",
        "",
        "## Daftar kandidat",
        "",
        "| Query | Chunk | Dokumen | Entity tercakup | Sumber |",
        "|---|---|---|---|---|",
    ]
    for query_id in sorted(candidates, key=lambda value: int(value[1:])):
        for item in candidates[query_id]:
            lines.append(
                f"| {query_id} | `{item['chunk_id']}` | {item['title']} | "
                f"{', '.join(item['covered'])} / {', '.join(item['entities'])} | "
                f"{'audit' if item['audit'] else 'otomatis'} |"
            )

    lines += [
        "",
        "## Ringkasan per query",
        "",
        "| Query | Kategori | Level 2 | Kandidat |",
        "|---|---|---|---|",
    ]
    level_two = collections.Counter(
        row["query_id"] for row in qrels if row["relevance_level"] == 2
    )
    for query_id in sorted(candidates, key=lambda value: int(value[1:])):
        lines.append(
            f"| {query_id} | {manifest[query_id]['category']} | {level_two[query_id]} | "
            f"{len(candidates[query_id])} |"
        )

    lines += [
        "",
        "## Yang perlu diputuskan adjudikator",
        "",
        "Untuk setiap baris, pilih salah satu:",
        "",
        "1. **Setuju** turunkan level 2 → 1, lalu ekspor ulang qrels dan bangun ulang payload.",
        "2. **Tolak** karena passage memang memuat seluruh jawaban walau entity lain tidak disebut.",
        "3. **Tunda** ke kurator bila butuh pengecekan bukti tambahan.",
        "",
        "## Dampak ke Complex Golden QA",
        "",
        "Tidak memblokir. Golden QA memakai level 1 dan level 2 sebagai evidence positif,",
        "jadi kedua level tetap masuk evidence. Perubahan level hanya memengaruhi klaim",
        "sufisiensi passage tunggal, bukan daftar evidence.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"kandidat: {total} passage / {len(candidates)} query")
    for query_id in sorted(candidates, key=lambda value: int(value[1:])):
        print(f"  {query_id}: {len(candidates[query_id])}")
    print(f"tulis {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
