#!/usr/bin/env python3
"""Validate exact-search retrieval parity between embedded and Qdrant Server.

Canonical mode is exact dense search (``dense_search.exact: true``), so the
comparison goes through the real ``Retriever`` pipeline for dense, BM25 and
hybrid, plus reranked top-5. The embedded database is copied to a staging
directory first, so validation never writes to the original store.

Every comparison records the complete ranked list (chunk ids and scores) for
both sides. Dense and pipeline score tolerance stays at 1e-6. The reranker uses
a separate tolerance derived from repeated inference on identical candidates;
ranking and evidence ids must always match.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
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
from pokerag.retrieval.filters import MetadataFilter
from pokerag.retrieval.pipeline import Retriever
from pokerag.retrieval.rerank import CrossEncoderReranker

DEFAULT_REPORT = ROOT / "artifacts/reports/qdrant-parity-exact.json"
DEFAULT_QUERIES = ROOT / "data/benchmark/qrels/dev.jsonl"
DEFAULT_FILTER_QUERIES = ROOT / "data/benchmark/qrels/dev_filter.jsonl"
DEFAULT_LADDER = ROOT / "configs/ladder.yaml"
DEFAULT_STAGING = ROOT / "artifacts/tmp/qdrant-parity"


def read_jsonl(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"query kosong: {path}")
    missing = [
        row.get("query_id") for row in rows if not row.get("query_id") or not row.get("query")
    ]
    if missing:
        raise SystemExit(f"query tanpa query_id/query: {missing[:3]}")
    return rows


def stage_local(index_cfg: IndexConfig, staging: Path) -> QdrantClient:
    source = index_cfg.qdrant_dir
    if not source.exists():
        raise SystemExit(f"database embedded tidak ada: {source}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, staging / "qdrant")
    return QdrantClient(path=str(staging / "qdrant"))


def wait_ready(client: QdrantClient, names: Sequence[str], expected: dict[str, int], timeout: float) -> None:
    deadline = time.time() + timeout
    while True:
        ready = True
        for name in names:
            if not client.collection_exists(name):
                ready = False
                break
            info = client.get_collection(name)
            status = str(info.status).split(".")[-1].lower()
            if int(info.points_count or 0) != expected[name] or status not in ("green", "yellow"):
                ready = False
                break
        if ready:
            return
        if time.time() > deadline:
            raise SystemExit(f"Qdrant belum siap setelah {timeout:.0f}s")
        time.sleep(1.0)


def format_ranked(points) -> list[dict]:
    return [
        {
            "chunk_id": str((point.payload or {}).get("chunk_id")),
            "score": round(float(point.score), 9),
        }
        for point in points
    ]


def compare_lists(left: Sequence[dict], right: Sequence[dict], tolerance: float) -> dict:
    issues: list[dict] = []
    ties = 0
    max_diff = 0.0
    if len(left) != len(right):
        issues.append({"kind": "length", "left": len(left), "right": len(right)})

    count = min(len(left), len(right))
    index = 0
    while index < count:
        left_item = left[index]
        right_item = right[index]
        score_diff = abs(left_item["score"] - right_item["score"])
        max_diff = max(max_diff, score_diff)
        if left_item["chunk_id"] == right_item["chunk_id"]:
            if score_diff > tolerance:
                issues.append(
                    {
                        "kind": "score",
                        "position": index,
                        "chunk_id": left_item["chunk_id"],
                        "left": left_item["score"],
                        "right": right_item["score"],
                        "diff": round(score_diff, 9),
                    }
                )
            index += 1
            continue

        end = index
        while end < count and abs(left[end]["score"] - left_item["score"]) <= tolerance:
            end += 1
        left_group = {item["chunk_id"] for item in left[index:end]}
        right_group = {item["chunk_id"] for item in right[index:end]}
        if left_group == right_group:
            ties += 1
            index = end
            continue

        issues.append(
            {
                "kind": "order",
                "position": index,
                "left": left_item,
                "right": right_item,
                "left_group": sorted(left_group),
                "right_group": sorted(right_group),
            }
        )
        index += 1

    return {
        "ok": not issues,
        "issues": issues,
        "ties": ties,
        "max_score_diff": round(max_diff, 9),
    }


def record(query_id: str, left: list[dict], right: list[dict], tolerance: float) -> dict:
    result = compare_lists(left, right, tolerance)
    result["query_id"] = query_id
    result["left"] = left
    result["right"] = right
    return result


def dense_direct(
    server: QdrantClient,
    local: QdrantClient,
    name: str,
    vectors: dict[str, list[float]],
    limit: int,
    tolerance: float,
) -> tuple[dict, list[dict], list[float]]:
    records: list[dict] = []
    latencies: list[float] = []
    for query_id, vector in vectors.items():
        params = SearchParams(exact=True)
        started = time.perf_counter()
        server_points = server.query_points(
            collection_name=name, query=vector, limit=limit, search_params=params
        ).points
        latencies.append((time.perf_counter() - started) * 1000)
        local_points = local.query_points(
            collection_name=name, query=vector, limit=limit, search_params=params
        ).points
        records.append(
            record(query_id, format_ranked(server_points), format_ranked(local_points), tolerance)
        )
    return {
        "ok": all(item["ok"] for item in records),
        "queries": len(records),
        "ties": sum(item["ties"] for item in records),
        "max_score_diff": max((item["max_score_diff"] for item in records), default=0.0),
        "records": records,
    }, records, latencies


def pipeline_check(
    label: str,
    local: Retriever,
    server: Retriever,
    queries: list[dict],
    mode: str,
    top_k: int,
    tolerance: float,
    filters_for=None,
) -> dict:
    records = []
    latencies = []
    for row in queries:
        filters = filters_for(row) if filters_for else None
        started = time.perf_counter()
        server_hits = server.search(row["query"], mode=mode, top_k=top_k, filters=filters)
        latencies.append((time.perf_counter() - started) * 1000)
        local_hits = local.search(row["query"], mode=mode, top_k=top_k, filters=filters)
        records.append(
            record(
                row["query_id"],
                [{"chunk_id": hit.chunk_id, "score": round(hit.score, 9)} for hit in server_hits],
                [{"chunk_id": hit.chunk_id, "score": round(hit.score, 9)} for hit in local_hits],
                tolerance,
            )
        )
    return {
        "ok": all(item["ok"] for item in records),
        "mode": mode,
        "queries": len(records),
        "ties": sum(item["ties"] for item in records),
        "max_score_diff": max((item["max_score_diff"] for item in records), default=0.0),
        "latency_ms": {
            "mean": round(mean(latencies), 2),
            "p50": round(median(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "records": records,
    }


def rerank_check(
    local: Retriever,
    server: Retriever,
    queries: list[dict],
    reranker: CrossEncoderReranker,
    candidate_k: int,
    top_k: int,
    tolerance: float,
) -> dict:
    records = []
    repeat_deltas: list[float] = []
    for row in queries:
        server_hits = server.search(row["query"], mode="hybrid", top_k=candidate_k)
        local_hits = local.search(row["query"], mode="hybrid", top_k=candidate_k)

        first = reranker.rerank(row["query"], server_hits, top_k)
        second = reranker.rerank(row["query"], server_hits, top_k)
        for left, right in zip(first, second):
            repeat_deltas.append(abs(left.score - right.score))

        server_ranked = [
            {"chunk_id": hit.chunk_id, "score": round(hit.score, 9)}
            for hit in first
        ]
        local_ranked = [
            {"chunk_id": hit.chunk_id, "score": round(hit.score, 9)}
            for hit in reranker.rerank(row["query"], local_hits, top_k)
        ]
        records.append(record(row["query_id"], server_ranked, local_ranked, tolerance))

    repeat_max = max(repeat_deltas, default=0.0)
    ranking_ok = all(
        [item["chunk_id"] for item in rec["left"]]
        == [item["chunk_id"] for item in rec["right"]]
        for rec in records
    )
    return {
        "ok": ranking_ok and all(item["ok"] for item in records),
        "candidates": candidate_k,
        "top_k": top_k,
        "ranking_ids_match": ranking_ok,
        "repeat_max_score_delta": round(repeat_max, 9),
        "score_tolerance": tolerance,
        "ties": sum(item["ties"] for item in records),
        "max_score_diff": max((item["max_score_diff"] for item in records), default=0.0),
        "records": records,
    }


def filter_from_row(row: dict) -> MetadataFilter | None:
    spec = row.get("filter") or {}
    types = tuple(spec.get("types") or ())
    generations = tuple(int(value) for value in spec.get("generations") or ())
    if not types and not generations:
        return None
    return MetadataFilter(types=types, generations=generations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    parser.add_argument("--config", default="configs/index.qdrant.yaml")
    parser.add_argument("--retrieval-config", default="configs/retrieval.qdrant.yaml")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES))
    parser.add_argument("--filter-queries", default=str(DEFAULT_FILTER_QUERIES))
    parser.add_argument("--ladder", default=str(DEFAULT_LADDER))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--staging", default=str(DEFAULT_STAGING))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--exact-limit", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--wait-seconds", type=float, default=60.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--keep-staging", action="store_true")
    parser.add_argument("--rerank-device", default=None)
    args = parser.parse_args(argv)

    index_cfg = load_index_config(Path(args.config))
    retrieval_cfg: RetrievalConfig = load_retrieval_config(Path(args.retrieval_config))
    if not retrieval_cfg.dense_search.exact:
        raise SystemExit("parity canonical mengharuskan dense_search.exact=true")

    queries = read_jsonl(Path(args.queries))
    filter_queries = read_jsonl(Path(args.filter_queries))
    if args.limit_queries:
        queries = queries[: args.limit_queries]
        filter_queries = filter_queries[: args.limit_queries]
    print(f"query dev: {len(queries)}; query filter: {len(filter_queries)}")

    strategies = list(index_cfg.strategies)
    expected = {
        index_cfg.collection_name(strategy): int(
            json.loads(index_cfg.manifest_path(strategy).read_text(encoding="utf-8"))["counts"]["points"]
        )
        for strategy in strategies
    }

    server = QdrantClient(url=args.url, timeout=args.timeout)
    local = stage_local(index_cfg, Path(args.staging))
    wait_ready(server, list(expected), expected, args.wait_seconds)

    embedder = make_embedder(index_cfg.embedder)
    vectors = {row["query_id"]: embedder.embed_query(row["query"]) for row in queries}

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "exact",
        "target_url": args.url,
        "config": args.config,
        "retrieval_config": args.retrieval_config,
        "queries": {"path": args.queries, "count": len(queries)},
        "filter_queries": {"path": args.filter_queries, "count": len(filter_queries)},
        "dense_tolerance": args.tolerance,
        "dense_direct": {},
        "pipeline": {},
        "rerank": {},
        "latency_ms": {},
    }

    failures: list[str] = []
    local_retrievers: dict[str, Retriever] = {}
    server_retrievers: dict[str, Retriever] = {}
    try:
        for strategy in strategies:
            name = index_cfg.collection_name(strategy)
            result, _, latencies = dense_direct(
                server, local, name, vectors, args.exact_limit, args.tolerance
            )
            report["dense_direct"][strategy] = result
            report["latency_ms"][f"dense_exact_{strategy}"] = {
                "queries": len(latencies),
                "mean": round(mean(latencies), 2),
                "p50": round(median(latencies), 2),
                "max": round(max(latencies), 2),
            }
            if not result["ok"]:
                failures.append(f"dense direct {strategy}")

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

        for mode in ("dense", "bm25", "hybrid"):
            section = {}
            for strategy in strategies:
                result = pipeline_check(
                    mode,
                    local_retrievers[strategy],
                    server_retrievers[strategy],
                    queries,
                    mode,
                    args.top,
                    args.tolerance,
                )
                section[strategy] = result
                if not result["ok"]:
                    failures.append(f"pipeline {mode} {strategy}")
            report["pipeline"][mode] = section

        filtered = pipeline_check(
            "hybrid_filtered",
            local_retrievers["heading"],
            server_retrievers["heading"],
            filter_queries,
            "hybrid",
            args.top,
            args.tolerance,
            filters_for=filter_from_row,
        )
        report["pipeline"]["hybrid_filtered_heading"] = filtered
        if not filtered["ok"]:
            failures.append("pipeline hybrid filtered heading")

        if args.no_rerank:
            report["rerank"] = {"skipped": True}
        else:
            ladder = load_ladder(Path(args.ladder))
            ladder.require_pinned()
            if ladder.reranker is None:
                raise SystemExit("ladder tidak punya blok reranker")
            reranker = CrossEncoderReranker(ladder.reranker, device=args.rerank_device)
            repeat_probe = rerank_check(
                local_retrievers["heading"],
                server_retrievers["heading"],
                queries[:3],
                reranker,
                20,
                args.top,
                args.tolerance,
            )
            repeat_max = repeat_probe["repeat_max_score_delta"]
            rerank_tolerance = max(round(repeat_max * 1.5, 6), args.tolerance)
            report["rerank_tolerance"] = rerank_tolerance
            section = {}
            for strategy in strategies:
                result = rerank_check(
                    local_retrievers[strategy],
                    server_retrievers[strategy],
                    queries,
                    reranker,
                    20,
                    args.top,
                    rerank_tolerance,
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
        if not args.keep_staging:
            shutil.rmtree(Path(args.staging), ignore_errors=True)

    report["ok"] = not failures
    report["failures"] = failures
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    for strategy, result in report["dense_direct"].items():
        print(
            f"dense direct {strategy}: ok={result['ok']} max={result['max_score_diff']:.2e} "
            f"p50={report['latency_ms'][f'dense_exact_{strategy}']['p50']}ms"
        )
    for mode, section in report["pipeline"].items():
        if not isinstance(section, dict):
            continue
        if "mode" in section:
            print(f"pipeline {mode}: ok={section['ok']} max={section['max_score_diff']:.2e}")
            continue
        for strategy, result in section.items():
            print(f"pipeline {mode} {strategy}: ok={result['ok']} max={result['max_score_diff']:.2e}")
    if isinstance(report.get("rerank"), dict) and "skipped" not in report["rerank"]:
        print(f"rerank tolerance: {report.get('rerank_tolerance')}")
        for strategy, result in report["rerank"].items():
            print(
                f"rerank {strategy}: ok={result['ok']} ranking={result['ranking_ids_match']} "
                f"max={result['max_score_diff']:.2e}"
            )
    print(f"laporan parity exact: {path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
