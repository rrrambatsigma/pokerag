#!/usr/bin/env python3
"""Validate retrieval parity between embedded Qdrant and Qdrant Server.

Mandatory checks:

* exact dense search on all three chunking strategies,
* BM25 retrieval through the pipeline,
* hybrid retrieval through the pipeline.

Reported checks:

* reranked top-5 on the same dev queries,
* ties and score differences.

The script never changes retrieval settings. A substantive mismatch exits
non-zero so the embedded configuration stays the default until reviewed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.models import SearchParams

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pokerag.index.config import IndexConfig, load_index_config
from pokerag.index.embedders import make_embedder
from pokerag.llm.config import load_ladder
from pokerag.retrieval.config import RetrievalConfig, load_retrieval_config
from pokerag.retrieval.pipeline import Retriever
from pokerag.retrieval.rerank import CrossEncoderReranker

DEFAULT_REPORT = ROOT / "artifacts/reports/qdrant-parity.json"
DEFAULT_QUERIES = ROOT / "data/benchmark/qrels/dev.jsonl"
DEFAULT_LADDER = ROOT / "configs/ladder.yaml"


def load_queries(path: Path, limit: int | None) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"query dev kosong: {path}")
    missing = [row.get("query_id") for row in rows if not row.get("query") or not row.get("query_id")]
    if missing:
        raise SystemExit(f"query dev tanpa query_id/query: {missing[:3]}")
    print(f"query dev: {len(rows)} baris dari {path}")
    return rows[:limit] if limit else rows


def wait_ready(
    client: QdrantClient, names: Sequence[str], expected: dict[str, int], timeout: float
) -> None:
    deadline = time.time() + timeout
    while True:
        ready = True
        for name in names:
            if not client.collection_exists(name):
                ready = False
                break
            info = client.get_collection(name)
            count = int(info.points_count or 0)
            status = str(info.status).split(".")[-1].lower()
            if count != expected[name] or status not in ("green", "yellow"):
                ready = False
                break
        if ready:
            return
        if time.time() > deadline:
            raise SystemExit(f"Qdrant belum siap setelah {timeout:.0f}s: {names}")
        time.sleep(1.0)


def ranked(points) -> list[tuple[str, float]]:
    return [
        (str((point.payload or {}).get("chunk_id")), float(point.score))
        for point in points
    ]


def compare_ranked(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
    tolerance: float,
) -> dict:
    if len(left) != len(right):
        return {
            "ok": False,
            "reason": f"jumlah hasil berbeda: {len(left)} vs {len(right)}",
            "ties": 0,
            "max_score_diff": 0.0,
        }

    max_diff = 0.0
    ties = 0
    index = 0
    while index < len(left):
        left_id, left_score = left[index]
        right_id, right_score = right[index]
        score_diff = abs(left_score - right_score)
        max_diff = max(max_diff, score_diff)
        if left_id == right_id:
            if score_diff > tolerance:
                return {
                    "ok": False,
                    "reason": (
                        f"skor berbeda pada posisi {index}: {left_score:.6f} vs "
                        f"{right_score:.6f}"
                    ),
                    "ties": ties,
                    "max_score_diff": max_diff,
                }
            index += 1
            continue

        end = index
        while end < len(left) and abs(left[end][1] - left_score) <= tolerance:
            end += 1
        right_group = right[index:end]
        left_group = left[index:end]
        if {item[0] for item in left_group} == {item[0] for item in right_group}:
            ties += 1
            index = end
            continue

        return {
            "ok": False,
            "reason": (
                f"urutan berbeda pada posisi {index}: {left_id} vs {right_id} "
                f"(skor {left_score:.6f} vs {right_score:.6f})"
            ),
            "ties": ties,
            "max_score_diff": max_diff,
        }

    return {"ok": True, "ties": ties, "max_score_diff": max_diff}


def exact_dense(
    client: QdrantClient,
    name: str,
    vectors: dict[str, list[float]],
    limit: int,
    tolerance: float,
    local_client: QdrantClient,
) -> dict:
    failures: list[str] = []
    ties = 0
    max_diff = 0.0
    for query_id, vector in vectors.items():
        params = SearchParams(exact=True)
        left = ranked(
            client.query_points(
                collection_name=name, query=vector, limit=limit, search_params=params
            ).points
        )
        right = ranked(
            local_client.query_points(
                collection_name=name, query=vector, limit=limit, search_params=params
            ).points
        )
        result = compare_ranked(left, right, tolerance)
        ties += result["ties"]
        max_diff = max(max_diff, result["max_score_diff"])
        if not result["ok"]:
            failures.append(f"{query_id}: {result['reason']}")
    return {"ok": not failures, "failures": failures, "ties": ties, "max_score_diff": max_diff}


def pipeline_parity(
    local: Retriever,
    server: Retriever,
    queries: list[dict],
    mode: str,
    top_k: int,
    tolerance: float,
) -> dict:
    failures: list[str] = []
    ties = 0
    max_diff = 0.0
    for row in queries:
        left = [(hit.chunk_id, hit.score) for hit in server.search(row["query"], mode=mode, top_k=top_k)]
        right = [(hit.chunk_id, hit.score) for hit in local.search(row["query"], mode=mode, top_k=top_k)]
        result = compare_ranked(left, right, tolerance)
        ties += result["ties"]
        max_diff = max(max_diff, result["max_score_diff"])
        if not result["ok"]:
            failures.append(f"{row['query_id']}: {result['reason']}")
    return {"ok": not failures, "failures": failures, "ties": ties, "max_score_diff": max_diff}


def rerank_parity(
    local: Retriever,
    server: Retriever,
    queries: list[dict],
    reranker: CrossEncoderReranker,
    top_k: int,
    tolerance: float,
) -> dict:
    failures: list[str] = []
    ties = 0
    max_diff = 0.0
    for row in queries:
        left = reranker.rerank(
            row["query"], server.search(row["query"], mode="hybrid", top_k=20), top_k
        )
        right = reranker.rerank(
            row["query"], local.search(row["query"], mode="hybrid", top_k=20), top_k
        )
        result = compare_ranked(
            [(hit.chunk_id, hit.score) for hit in left],
            [(hit.chunk_id, hit.score) for hit in right],
            tolerance,
        )
        ties += result["ties"]
        max_diff = max(max_diff, result["max_score_diff"])
        if not result["ok"]:
            failures.append(f"{row['query_id']}: {result['reason']}")
    return {"ok": not failures, "failures": failures, "ties": ties, "max_score_diff": max_diff}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    parser.add_argument("--config", default="configs/index.serve.yaml")
    parser.add_argument("--retrieval-config", default="configs/retrieval.serve.yaml")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES))
    parser.add_argument("--ladder", default=str(DEFAULT_LADDER))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--exact-limit", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--wait-seconds", type=float, default=60.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--rerank-device", default=None)
    args = parser.parse_args(argv)

    index_cfg = load_index_config(Path(args.config))
    retrieval_cfg: RetrievalConfig = load_retrieval_config(Path(args.retrieval_config))
    queries = load_queries(Path(args.queries), args.limit_queries)
    strategies = list(index_cfg.strategies)

    server = QdrantClient(url=args.url, timeout=args.timeout)
    local = QdrantClient(path=str(index_cfg.qdrant_dir))
    expected = {
        index_cfg.collection_name(strategy): int(
            json.loads(index_cfg.manifest_path(strategy).read_text(encoding="utf-8"))["counts"]["points"]
        )
        for strategy in strategies
    }
    names = list(expected)
    wait_ready(server, names, expected, args.wait_seconds)

    embedder = make_embedder(index_cfg.embedder)
    vectors = {row["query_id"]: embedder.embed_query(row["query"]) for row in queries}

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_url": args.url,
        "queries": {"path": args.queries, "count": len(queries)},
        "tolerance": args.tolerance,
        "dense_exact": {},
        "bm25": {},
        "hybrid": {},
        "rerank": {},
    }

    failures: list[str] = []
    local_retrievers: dict[str, Retriever] = {}
    server_retrievers: dict[str, Retriever] = {}
    try:
        for strategy in strategies:
            name = index_cfg.collection_name(strategy)
            result = exact_dense(
                server, name, vectors, args.exact_limit, args.tolerance, local
            )
            report["dense_exact"][strategy] = result
            if not result["ok"]:
                failures.append(f"dense exact {strategy}")

        local_retrievers = {
            strategy: Retriever(
                retrieval_cfg, index_cfg=index_cfg, strategy=strategy, client=local
            )
            for strategy in strategies
        }
        server_retrievers = {
            strategy: Retriever(
                retrieval_cfg, index_cfg=index_cfg, strategy=strategy, client=server
            )
            for strategy in strategies
        }

        for mode in ("bm25", "hybrid"):
            section = {}
            for strategy in strategies:
                result = pipeline_parity(
                    local_retrievers[strategy],
                    server_retrievers[strategy],
                    queries,
                    mode,
                    args.top,
                    args.tolerance,
                )
                section[strategy] = result
                if not result["ok"]:
                    failures.append(f"{mode} {strategy}")
            report[mode] = section

        if args.no_rerank:
            report["rerank"] = {"skipped": True, "reason": "--no-rerank"}
        else:
            ladder = load_ladder(Path(args.ladder))
            ladder.require_pinned()
            if ladder.reranker is None:
                raise SystemExit("ladder tidak punya blok reranker")
            reranker = CrossEncoderReranker(ladder.reranker, device=args.rerank_device)
            section = {}
            for strategy in strategies:
                result = rerank_parity(
                    local_retrievers[strategy],
                    server_retrievers[strategy],
                    queries,
                    reranker,
                    args.top,
                    args.tolerance,
                )
                section[strategy] = result
                if not result["ok"]:
                    failures.append(f"rerank {strategy}")
            report["rerank"] = section
    finally:
        for retriever in local_retrievers.values():
            retriever.close()
        for retriever in server_retrievers.values():
            retriever.close()
        local.close()
        server.close()

    report["ok"] = not failures
    report["failures"] = failures
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    for section in ("dense_exact", "bm25", "hybrid", "rerank"):
        values = report[section]
        if isinstance(values, dict) and "skipped" in values:
            print(f"{section}: dilewati")
            continue
        for strategy, result in values.items():
            print(
                f"{section} {strategy}: ok={result['ok']} ties={result['ties']} "
                f"max_diff={result['max_score_diff']:.2e}"
            )
    print(f"laporan parity: {path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
