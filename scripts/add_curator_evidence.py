#!/usr/bin/env python3
"""Add curator-verified infobox evidence for multi-hop queries.

Twelve multi-hop questions compare two Pokemon, but the retrieval pool only
contained the Infobox chunk of one of the two. The other Pokemon's egg group
never appeared in the pool, so the annotators could not label it and the gold
answer was impossible to write.

This script does not re-annotate. It takes the missing Infobox chunk from the
frozen corpus, checks that it literally contains the "Egg Groups" line, and
records it as an addendum with explicit provenance:

- annotator "curator"
- annotation_rule "curator-addendum-v1"
- outside_pool true when the chunk was never offered to the annotators
- curator_quote with the exact line that supports the label

Outputs:
- artifacts/answers/qrels-curator-addendum.jsonl  (only the new rows)
- artifacts/answers/qrels-merged.jsonl            (original + addendum)
- artifacts/answers/curator-addendum.md           (human-readable audit)
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
QRELS = ROOT / "artifacts/answers/qrels-adjudicated.jsonl"
QUERIES = ROOT.parent / "pokerag-annotator/data/queries.csv"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
ADDENDUM = ROOT / "artifacts/answers/qrels-curator-addendum.jsonl"
MERGED = ROOT / "artifacts/answers/qrels-merged.jsonl"
REPORT = ROOT / "artifacts/answers/curator-addendum.md"

# Reviewed by hand: every one is an egg-group yes/no question whose pool
# contained the Infobox of only one of the two entities.
QUERY_IDS = [
    "q0002",
    "q0011",
    "q0029",
    "q0031",
    "q0036",
    "q0039",
    "q0044",
    "q0050",
    "q0055",
    "q0074",
    "q0076",
    "q0094",
]

# Complete evidence, but the adjudicated query row says answerable=false.
ANSWERABLE_FIXES = ["q0057", "q0062", "q0085", "q0099"]

QUESTION = re.compile(r"^Are (\w+) and (\w+) both in the (.+?) egg group\?$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_chunks() -> dict[str, dict]:
    rows = pq.read_table(
        SNAPSHOT / "chunks/heading.parquet",
        columns=[
            "chunk_id",
            "doc_id",
            "revid",
            "heading_path",
            "char_start",
            "char_end",
            "text",
        ],
    ).to_pylist()
    return {row["chunk_id"]: row for row in rows}


def load_titles() -> dict[str, str]:
    rows = pq.read_table(
        SNAPSHOT / "documents.parquet", columns=["doc_id", "title"]
    ).to_pylist()
    return {row["title"].replace(" (Pokémon)", ""): row["doc_id"] for row in rows}


def egg_group_line(text: str) -> str | None:
    match = re.search(r"^Egg Groups? [^\n]+$", text, re.MULTILINE)
    return match.group(0) if match else None


def groups_from_line(line: str) -> list[str]:
    value = re.split(r"Egg Groups? ", line, maxsplit=1)[1].strip()
    value = value.split("|", 1)[0].strip()
    return [part.strip() for part in value.split(" and ") if part.strip()]


def main() -> int:
    rows = [
        json.loads(line)
        for line in QRELS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = {
        row["query_id"]: row
        for row in csv.DictReader(QUERIES.open(encoding="utf-8", newline=""))
    }
    chunks = load_chunks()
    titles = load_titles()

    infobox: dict[str, dict] = {}
    for chunk in chunks.values():
        if json.loads(chunk["heading_path"]) == ["Infobox"]:
            infobox[chunk["doc_id"]] = chunk

    pool_path = ROOT / "artifacts/pool/pool.jsonl"
    pools = {
        json.loads(line)["query_id"]: json.loads(line)
        for line in pool_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    evidence: dict[str, dict[str, int]] = {}
    query_rows: dict[str, dict] = {}
    for row in rows:
        if not row.get("chunk_id"):
            query_rows[row["query_id"]] = row
            continue
        evidence.setdefault(row["query_id"], {})[row["chunk_id"]] = int(
            row["relevance_level"]
        )

    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    addendum: list[dict] = []
    merged: list[dict] = []
    table: list[str] = []
    decisions: list[str] = []
    added: dict[str, int] = {}

    for query_id in QUERY_IDS:
        query = queries[query_id]
        match = QUESTION.match(query["text"])
        if not match:
            raise SystemExit(f"{query_id}: pertanyaan tidak sesuai pola: {query['text']}")
        first, second, target = match.groups()
        target = target.strip()

        pool_chunks = {chunk["chunk_id"] for chunk in pools[query_id]["chunks"]}
        both = True
        for entity in (first, second):
            doc_id = titles.get(entity)
            if doc_id is None:
                raise SystemExit(f"{query_id}: dokumen {entity} tidak ada di corpus")
            chunk = infobox.get(doc_id)
            if chunk is None:
                raise SystemExit(f"{query_id}: {entity} tidak punya chunk Infobox")
            line = egg_group_line(chunk["text"])
            if line is None:
                raise SystemExit(f"{query_id}: {entity} tanpa baris Egg Groups")
            groups = groups_from_line(line)
            if target not in groups:
                both = False
            if evidence.get(query_id, {}).get(chunk["chunk_id"], 0) >= 1:
                continue

            in_pool = chunk["chunk_id"] in pool_chunks
            addendum.append(
                {
                    "schema_version": "3.0",
                    "qrels_id": f"{query_id}-curator-{chunk['chunk_id'][:8]}",
                    "query_id": query_id,
                    "query_text": query["text"],
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "revid": chunk["revid"],
                    "char_start": chunk["char_start"],
                    "char_end": chunk["char_end"],
                    "relevance_level": 1,
                    "answerable": True,
                    "outside_pool": not in_pool,
                    "outside_note": (
                        "Infobox tidak masuk pool retrieval; ditambahkan kurator."
                        if not in_pool
                        else "Infobox ada di pool tetapi belum berlabel evidence."
                    ),
                    "annotator": "curator",
                    "status": "done",
                    "annotation_rule": "curator-addendum-v1",
                    "pool_sha256": query_rows[query_id]["pool_sha256"],
                    "exported_at": stamp,
                    "curator_reason": (
                        f"Egg group {entity} hanya ada di Infobox; pool tidak memuatnya, "
                        "sehingga label ganda tidak mungkin dikerjakan anotator."
                    ),
                    "curator_quote": line,
                }
            )
            added[query_id] = added.get(query_id, 0) + 1
            table.append(
                f"| {query_id} | {entity} | `{chunk['chunk_id'][:8]}` | "
                f"{'ya' if in_pool else 'tidak'} | {', '.join(groups)} |"
            )

        expected = "Yes" if both else "No"
        decisions.append(
            f"- **{query_id}** `{query['text']}` → **{expected}** "
            f"(+{added.get(query_id, 0)} chunk)"
        )

        for row in rows:
            if row["query_id"] != query_id:
                continue
            if row.get("chunk_id") is None:
                updated = dict(row)
                updated["answerable"] = True
                updated["answerable_before_addendum"] = row["answerable"]
                updated["curator_addendum"] = True
                updated["curator_expected_answer"] = expected
                updated["curator_note"] = (
                    "Evidence entitas kedua ditambahkan kurator dari Infobox."
                )
                merged.append(updated)
            else:
                merged.append(row)
        merged.extend(
            row for row in addendum if row["query_id"] == query_id
        )

    # Queries outside the addendum keep their rows unchanged, in order.
    handled = set(QUERY_IDS)
    merged = [
        row for row in merged if row["query_id"] in handled
    ] + [row for row in rows if row["query_id"] not in handled]

    # A comparison needs both passages, so neither side is a standalone answer.
    # Make every named entity's Infobox evidence share the lowest level, which
    # never upgrades a human label and removes 2-vs-1 pairs inside one query.
    level_changes: list[str] = []
    for query_id, query in queries.items():
        if query["slice"] != "multi_hop":
            continue
        match = QUESTION.match(query["text"])
        if not match:
            continue
        relevant = [
            row
            for row in merged
            if row["query_id"] == query_id
            and row.get("chunk_id")
            and row.get("relevance_level") in (1, 2)
        ]
        if len(relevant) < 2:
            continue
        # Every query here compares two entities, so no single passage answers
        # it. The annotation rule gives level 1 to both sides.
        lowest = 1
        for row in relevant:
            if row["relevance_level"] == lowest:
                continue
            entity = next(
                (name for name, doc_id in titles.items() if doc_id == row["doc_id"]),
                row["doc_id"],
            )
            level_changes.append(
                f"- `{query_id}` {entity}: {row['relevance_level']} → {lowest}"
            )
            row["relevance_level"] = lowest
            row["curator_level_fix"] = "curator-multihop-min-v1"
            row["curator_note"] = (
                "Level disamakan dengan sisi lain; jawaban butuh kedua passage."
            )

    # Four multi-hop rows were flagged answerable=false even though both
    # Infobox chunks were in the pool and labeled 1. No new evidence is needed;
    # only the flag is inconsistent with the labels.
    for row in merged:
        if row.get("chunk_id") is None and row["query_id"] in ANSWERABLE_FIXES:
            row["answerable_before_addendum"] = row["answerable"]
            row["answerable"] = True
            row["curator_flag_fix"] = "curator-consistency-v1"
            row["curator_note"] = (
                "Kedua Infobox entitas sudah berlabel 1; flag answerable sebelumnya keliru."
            )

    # merged was built per query; preserve a stable query order.
    order = {query_id: index for index, query_id in enumerate(sorted(query_rows))}
    merged.sort(key=lambda row: (order[row["query_id"]], row.get("chunk_id") or ""))

    ADDENDUM.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in addendum),
        encoding="utf-8",
    )
    MERGED.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in merged),
        encoding="utf-8",
    )
    REPORT.write_text(
        "\n".join(
            [
                "# Curator addendum: egg-group evidence",
                "",
                f"Generated {stamp}. Corpus `{SNAPSHOT.name}`.",
                "",
                "These rows were **not** double-annotated. The curator added them",
                "because the retrieval pool never offered the Infobox chunk of one or",
                "both entities, so no annotator could have produced this evidence.",
                "Every label is backed by the literal `Egg Groups` line below.",
                "",
                "| Query | Entity | Chunk | In pool | Egg Groups |",
                "|---|---|---|---|---|",
                *table,
                "",
                "## Level",
                "",
                "Both Infobox chunks are labeled **1**, not 2. The annotation rule",
                "says a passage that only answers together with another passage gets",
                "1, not 2. Added rows and the existing one-sided rows are aligned.",
                "",
                "## Expected answers",
                "",
                *decisions,
                "",
                "## Level normalization",
                "",
                "Inside one comparison query, every evidence passage now has the",
                "same level. The pass only lowers a label, never raises one.",
                "",
                *(level_changes or ["- Tidak ada perubahan tambahan."]),
                "",
                "## Answerable flag corrections",
                "",
                "These four multi-hop rows already had both Infobox chunks in the pool",
                "labeled level 1, but the adjudicated query row said `answerable=false`.",
                "No evidence was added; only the flag was corrected.",
                "",
                *[f"- `{query_id}`" for query_id in ANSWERABLE_FIXES],
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"addendum: {len(addendum)} chunk · {len(added)} query")
    for query_id in QUERY_IDS:
        print(f"  {query_id}: +{added.get(query_id, 0)}")
    print(f"tulis {ADDENDUM.relative_to(ROOT)}")
    print(f"tulis {MERGED.relative_to(ROOT)}")
    print(f"tulis {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
