"""Run a ladder variant: ``pokerag-generate --variant B2 --queries queries.csv``."""

from __future__ import annotations

import argparse
import sys

from pokerag.llm.runner import run_variant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerag-generate", description=__doc__)
    parser.add_argument("--ladder", default="configs/ladder.cumulative.yaml")
    parser.add_argument("--variant", required=True, help="B0 sampai B6")
    parser.add_argument("--queries", required=True, help="CSV atau JSON query set")
    parser.add_argument("--run-index", type=int, default=0, help="indeks seed (0..2)")
    parser.add_argument("--limit", type=int, default=None, help="batasi jumlah query")
    parser.add_argument("--device", default=None, help="cuda atau cpu")
    parser.add_argument(
        "--mode",
        choices=("off", "dense", "bm25", "hybrid"),
        default=None,
        help="override mode retrieval, dipakai untuk A2",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override reranker, dipakai untuk A2",
    )
    parser.add_argument(
        "--planner",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override planner, dipakai untuk A3/A6",
    )
    parser.add_argument(
        "--verifier",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override verifier, dipakai untuk A3",
    )
    parser.add_argument(
        "--sufficiency",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="aktifkan/matikan evidence sufficiency B4",
    )
    parser.add_argument(
        "--retry",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="aktifkan/matikan retrieval retry B4",
    )
    parser.add_argument(
        "--sufficiency-threshold",
        type=float,
        default=None,
        help="override ambang sufficiency; default mengikuti ladder",
    )
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="muat generator dalam 4-bit NF4 (hemat VRAM)",
    )
    parser.add_argument(
        "--reranker-device",
        default=None,
        help="device reranker; cpu disarankan saat GPU 4 GB",
    )
    parser.add_argument("--out-root", default="artifacts/runs")
    parser.add_argument(
        "--trace",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="tulis traces.jsonl detail eksekusi (default: mati)",
    )
    parser.add_argument("--retrieval-config", default="configs/retrieval.v2.yaml")
    parser.add_argument("--strategy", default=None, help="override strategi chunking")
    parser.add_argument("--top-k", type=int, default=None, help="override evidence top-k")
    parser.add_argument("--candidate-k", type=int, default=None, help="override candidate budget")
    parser.add_argument(
        "--tools",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override tool availability; B6 prompt tetap dipakai",
    )
    parser.add_argument(
        "--research-protocol",
        default="not_assessed",
        help="label protokol riset yang dicatat di effective config",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="gagal jika folder run sudah ada",
    )
    args = parser.parse_args(argv)

    run_dir = run_variant(
        ladder_path=args.ladder,
        variant_name=args.variant,
        queries_path=args.queries,
        run_index=args.run_index,
        limit=args.limit,
        device=args.device,
        mode=args.mode,
        rerank=args.rerank,
        planner=args.planner,
        verifier=args.verifier,
        sufficiency=args.sufficiency,
        retry=args.retry,
        sufficiency_threshold=args.sufficiency_threshold,
        load_in_4bit=args.load_in_4bit,
        reranker_device=args.reranker_device,
        out_root=args.out_root,
        retrieval_config=args.retrieval_config,
        trace_enabled=args.trace,
        strategy=args.strategy,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        tools=args.tools,
        research_protocol=args.research_protocol,
        no_overwrite=args.no_overwrite,
    )
    print(f"run: {run_dir}")
    print(f"predictions: {run_dir / 'predictions.jsonl'}")
    print(f"manifest: {run_dir / 'manifest.json'}")
    print(f"requests: {run_dir / 'requests.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
