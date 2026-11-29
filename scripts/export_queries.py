#!/usr/bin/env python3
"""Export the frozen annotation pool's questions as a runner query set.

The annotator app keeps the query set inside ``pool.json`` (``query_id`` +
``query`` + ``chunks``). ``pokerag-generate`` and ``pokerag-eval build`` want a
flat query set whose text column is named ``text``, so this script projects the
pool down to ``{query_id, text, slice}`` and verifies the result.

Usage:
    python scripts/export_queries.py
    python scripts/export_queries.py --pool data/tmp/pool.json --out data/tmp/queries.jsonl
    python scripts/export_queries.py --download-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

POOL_URL = "https://pokerag-annotator.prayudahlah.dev/data/pool.json"
EXPECTED_QUERIES = 100
EXPECTED_PASSAGES = 2040
EXPECTED_POOL_SHA = "d8ae071a36de1fa64804b64f5a084707deaf4f79a8c08e3ed7875c25c246a22e"


def download(url: str, dest: Path) -> None:
    """Fetch the pool with a browser-like client (the host rejects urllib)."""
    from curl_cffi import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, impersonate="chrome", timeout=120)
    response.raise_for_status()
    dest.write_bytes(response.content)


def project(pool: dict) -> list[dict]:
    """Project pool queries onto the runner's query-set schema."""
    rows: list[dict] = []
    for query in pool.get("queries", []):
        query_id = str(query.get("query_id") or "").strip()
        text = str(query.get("query") or query.get("text") or "").strip()
        if not query_id or not text:
            raise ValueError(f"query tanpa id atau teks: {query_id!r}")
        rows.append(
            {
                "query_id": query_id,
                "text": text,
                "slice": str(query.get("slice") or ""),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=Path("data/tmp/pool.json"))
    parser.add_argument("--out", type=Path, default=Path("data/tmp/queries.jsonl"))
    parser.add_argument("--url", default=POOL_URL)
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="fetch the pool and stop before writing the query set",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even when the pool file already exists",
    )
    args = parser.parse_args(argv)

    if args.force or not args.pool.exists():
        print(f"unduh {args.url} -> {args.pool}")
        download(args.url, args.pool)

    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    sha = str(pool.get("pool_sha256") or "")
    queries = int(pool.get("n_queries") or 0)
    passages = int(pool.get("n_passages") or 0)

    print(f"pool: {queries} query, {passages} passage, sha {sha[:12]}")
    if sha and sha != EXPECTED_POOL_SHA:
        print(
            f"peringatan: pool_sha256 berbeda dari yang tercatat ({EXPECTED_POOL_SHA[:12]})",
            file=sys.stderr,
        )

    if args.download_only:
        return 0

    rows = project(pool)
    ids = [row["query_id"] for row in rows]
    problems: list[str] = []
    if len(rows) != EXPECTED_QUERIES:
        problems.append(f"jumlah query {len(rows)} != {EXPECTED_QUERIES}")
    if len(set(ids)) != len(ids):
        problems.append("query_id duplikat")
    if any(not row["text"] for row in rows):
        problems.append("ada query dengan teks kosong")
    if passages != EXPECTED_PASSAGES:
        problems.append(f"jumlah passage {passages} != {EXPECTED_PASSAGES}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    empty_slice = sum(1 for row in rows if not row["slice"])
    print(f"tulis {args.out}: {len(rows)} baris")
    print(f"slice kosong: {empty_slice} (hanya berpengaruh ke metrik per slice)")

    if problems:
        for problem in problems:
            print(f"gagal: {problem}", file=sys.stderr)
        return 1
    print("ok: query set cocok dengan pool yang dibekukan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
