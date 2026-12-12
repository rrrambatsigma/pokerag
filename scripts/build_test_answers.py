#!/usr/bin/env python3
"""Build the 83 gold-answer test tasks and their LLM drafts.

Evidence is taken only from the adjudicated qrels, levels 1 and 2. The
unanswerable slice is excluded. Drafts are generated with the OpenCode Go
OpenAI-compatible endpoint and cached per query, so a rerun resumes instead of
paying for the same call twice.

The output file is imported by the annotator at /answers.html. It is written
under artifacts/, never public data, because it contains test evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

DEFAULT_QRELS = "artifacts/answers/qrels-merged.jsonl"
DEFAULT_CHUNKS = "artifacts/corpus/pokerag-corpus-v2/chunks/heading.parquet"
DEFAULT_DOCS = "artifacts/corpus/pokerag-corpus-v2/documents.parquet"
DEFAULT_QUERIES = "../pokerag-annotator/data/queries.csv"
DEFAULT_OUT = "artifacts/answers/test.json"
DEFAULT_CACHE = "artifacts/answers/drafts.jsonl"
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"

SYSTEM_PROMPT = """You write gold answers for a Pokemon question-answering benchmark.

Rules:
1. Use only the EVIDENCE.
2. Answer the question directly in one or two short English sentences.
3. Do not cite sources, do not mention evidence numbers, and do not explain your reasoning.
4. If the evidence does not contain the answer, reply exactly: Not enough evidence in the corpus."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_slices(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["query_id"]: row["slice"] for row in csv.DictReader(handle)}


def load_qrels(path: Path) -> tuple[dict[str, str], dict[str, list[dict]]]:
    questions: dict[str, str] = {}
    evidence: dict[str, list[dict]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("chunk_id"):
            questions[row["query_id"]] = row["query_text"]
            continue
        if row.get("relevance_level") in (1, 2):
            evidence[row["query_id"]].append(row)
    return questions, evidence


def build_tasks(qrels: Path, chunks: Path, documents: Path, queries: Path) -> list[dict]:
    questions, evidence = load_qrels(qrels)
    slices = read_slices(queries)
    chunk_rows = {
        row["chunk_id"]: row
        for row in pq.read_table(
            chunks, columns=["chunk_id", "doc_id", "heading_path", "text"]
        ).to_pylist()
    }
    titles = {
        row["doc_id"]: row["title"]
        for row in pq.read_table(documents, columns=["doc_id", "title"]).to_pylist()
    }

    tasks: list[dict] = []
    for query_id in sorted(questions):
        if slices.get(query_id) == "unanswerable":
            continue
        if not evidence.get(query_id):
            continue
        items = []
        for row in sorted(
            evidence[query_id],
            key=lambda item: (-int(item["relevance_level"]), item["doc_id"], item["chunk_id"]),
        ):
            chunk = chunk_rows.get(row["chunk_id"])
            if chunk is None:
                raise SystemExit(f"{query_id}: chunk {row['chunk_id']} tidak ada di snapshot")
            items.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "title": titles.get(row["doc_id"], row["doc_id"]),
                    "heading": json.loads(chunk["heading_path"]),
                    "level": int(row["relevance_level"]),
                    "text": chunk["text"],
                }
            )
        tasks.append(
            {
                "task_id": f"gold-{query_id}",
                "query_id": query_id,
                "question": questions[query_id],
                "slice": slices.get(query_id, ""),
                "evidence": items,
                "draft": "",
            }
        )
    return tasks


def render_evidence(task: dict) -> str:
    blocks = []
    for index, item in enumerate(task["evidence"], start=1):
        heading = " > ".join(item["heading"]) if item["heading"] else "(no heading)"
        blocks.append(f"[{index}] {item['title']} | {heading}\n{item['text'].strip()}")
    return "\n\n".join(blocks)


def build_prompt(task: dict) -> str:
    return f"EVIDENCE\n{render_evidence(task)}\n\nQUESTION\n{task['question']}"


def evidence_sha256(task: dict) -> str:
    return sha256_text(json.dumps(task["evidence"], ensure_ascii=False, sort_keys=True))


def load_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cache[row["task_id"]] = row
    return cache


def append_cache(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def call_model(
    *,
    task: dict,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float,
    timeout: int,
    retries: int,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(task)},
        ],
        "temperature": temperature,
        "max_tokens": 300,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "pokerag-silver/1.0",
            # OpenCode Go routes requests per session; any stable id is accepted.
            "x-opencode-session": f"pokerag-silver-{uuid.uuid4().hex}",
        },
        method="POST",
    )
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError("respons tanpa choices")
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            text = str(content).strip()
            if not text:
                raise RuntimeError("jawaban kosong")
            return text
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as error:
            last = error
            if attempt < retries:
                wait = 2 ** (attempt + 1)
                print(f"  retry {attempt + 1}/{retries} untuk {task['task_id']}: {error}", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"{task['task_id']} gagal setelah {retries + 1} percobaan: {last}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qrels", default=DEFAULT_QRELS)
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS)
    parser.add_argument("--documents", default=DEFAULT_DOCS)
    parser.add_argument("--queries", default=DEFAULT_QUERIES)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--base-url", default=os.environ.get("OPENCODE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("OPENCODE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--refresh",
        default="",
        help="query id dipisah koma yang draft-nya wajib dibuat ulang",
    )
    parser.add_argument("--prepare-only", action="store_true", help="tulis task tanpa draft")
    args = parser.parse_args()

    qrels = Path(args.qrels)
    if not qrels.exists():
        raise SystemExit(f"qrels tidak ada: {qrels}")
    tasks = build_tasks(qrels, Path(args.chunks), Path(args.documents), Path(args.queries))
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"task: {len(tasks)} · evidence: {sum(len(task['evidence']) for task in tasks)}")
    if not tasks:
        raise SystemExit("tidak ada task")

    prompt_sha = sha256_text(SYSTEM_PROMPT)
    refresh = {item.strip() for item in args.refresh.split(",") if item.strip()}
    manifest = {
        "kind": "test",
        "version": "1",
        "qrels_sha256": sha256_file(qrels),
        "chunks_sha256": sha256_file(Path(args.chunks)),
        "queries_sha256": sha256_file(Path(args.queries)),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "base_url": args.base_url,
        "prompt_sha256": prompt_sha,
        "tasks": tasks,
    }

    if args.prepare_only:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"tulis {out} tanpa draft")
        return 0

    if args.api_key_file:
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    else:
        api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("API key kosong: isi OPENCODE_API_KEY atau --api-key-file")

    cache_path = Path(args.cache)
    cache = load_cache(cache_path)
    def needs_refresh(task: dict) -> bool:
        return task["task_id"] in refresh or task["query_id"] in refresh

    def cache_valid(task: dict) -> bool:
        row = cache.get(task["task_id"])
        if not row or not row.get("draft"):
            return False
        # New rows carry the evidence digest, so a changed prompt invalidates
        # them automatically. Old rows without it are refreshed only when asked.
        if row.get("evidence_sha256"):
            return row["evidence_sha256"] == evidence_sha256(task)
        return not needs_refresh(task)

    pending = [task for task in tasks if not cache_valid(task)]
    print(f"cache: {len(tasks) - len(pending)} · perlu dibuat: {len(pending)}")
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                call_model,
                task=task,
                api_key=api_key,
                base_url=args.base_url,
                model=args.model,
                temperature=args.temperature,
                timeout=args.timeout,
                retries=args.retries,
            ): task
            for task in pending
        }
        for index, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                draft = future.result()
            except Exception as error:  # noqa: BLE001 - report per query
                failures.append(task["task_id"])
                print(f"[{index}/{len(pending)}] GAGAL {task['task_id']}: {error}", file=sys.stderr)
                continue
            row = {
                "task_id": task["task_id"],
                "query_id": task["query_id"],
                "draft": draft,
                "model": args.model,
                "prompt_sha256": prompt_sha,
                "evidence_sha256": evidence_sha256(task),
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            append_cache(cache_path, row)
            cache[task["task_id"]] = row
            print(f"[{index}/{len(pending)}] {task['task_id']}: {draft[:100]}")

    for task in tasks:
        cached = cache.get(task["task_id"])
        if cached and cache_valid(task):
            task["draft"] = cached["draft"]
        elif cached:
            task["draft"] = ""

    if failures:
        raise SystemExit(f"{len(failures)} task gagal; ulangi perintah untuk melanjutkan: {failures[:5]}")
    empty = [task["task_id"] for task in tasks if not task["draft"]]
    if empty:
        raise SystemExit(f"draft kosong: {empty[:5]}")

    manifest["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"tulis {out} · {len(tasks)} task")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
