"""CLI: pokerag-experiment preflight|run|evaluate|aggregate|status."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pokerag.core.jsonl import read_json
from pokerag.experiments.aggregate import aggregate
from pokerag.experiments.evaluate import evaluate_experiment
from pokerag.experiments.preflight import preflight
from pokerag.experiments.rescore import rescore
from pokerag.experiments.runner import run_experiment
from pokerag.experiments.spec import load_spec


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _stage(args: argparse.Namespace) -> str | None:
    return args.stage


def cmd_preflight(args) -> int:
    spec = load_spec(args.spec, root=args.root)
    report = preflight(
        spec,
        root=args.root,
        stage=_stage(args),
        include_provisional=args.include_provisional,
        authorization_tokens=args.authorize_final,
    )
    _print(report)
    return 0 if report["ok"] else 2


def cmd_run(args) -> int:
    spec = load_spec(args.spec, root=args.root)
    stage = _stage(args) or spec.stage
    if args.dry_run:
        report = preflight(
            spec,
            root=args.root,
            stage=stage,
            include_provisional=args.include_provisional,
            authorization_tokens=args.authorize_final,
        )
        _print(report)
        return 0 if report["ok"] else 2
    if stage == "final":
        if not args.authorize_final:
            print("final membutuhkan --authorize-final <authorization-id>", file=sys.stderr)
            return 2
    try:
        result = run_experiment(
            spec,
            root=args.root,
            stage=stage,
            include_provisional=args.include_provisional,
            fail_fast=args.fail_fast,
            authorization_tokens=args.authorize_final,
        )
    except (PermissionError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    _print(result)
    return 0


def cmd_evaluate(args) -> int:
    _print(
        evaluate_experiment(
            args.experiment_dir,
            judgments_path=args.judgments,
            qrels_path=args.qrels,
            allow_legacy_judgments=args.allow_legacy_judgments,
            legacy_execution_sha256=args.legacy_execution_sha256,
        )
    )
    return 0


def cmd_aggregate(args) -> int:
    _print(aggregate(args.experiment_dir))
    return 0


def cmd_rescore(args) -> int:
    result = rescore(
        args.run,
        qrels=args.qrels,
        ks=[int(value) for value in args.ks.split(",") if value.strip()],
        output=args.output,
    )
    print(f"usable={result['result']['usable']} skipped={result['result']['skipped']}")
    print(f"evaluation_sha256={result['evaluation_sha256']}")
    if args.output:
        print(f"json: {args.output}")
    return 0


def cmd_status(args) -> int:
    path = Path(args.experiment_dir)
    for name in ("result.json", "evaluation.json", "aggregate.json"):
        item = path / name
        if item.is_file():
            _print(read_json(item))
            return 0
    print(f"belum ada status di {path}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerag-experiment")
    parser.add_argument("--root", default=".")
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preflight")
    pre.add_argument("spec")
    pre.add_argument("--stage", choices=("smoke", "dev", "pilot", "final"), default=None)
    pre.add_argument("--include-provisional", action="store_true")
    pre.add_argument("--authorize-final", action="append", default=None)
    pre.set_defaults(func=cmd_preflight)

    run = sub.add_parser("run")
    run.add_argument("spec")
    run.add_argument("--stage", choices=("smoke", "dev", "pilot", "final"), default=None)
    run.add_argument("--include-provisional", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--fail-fast", action="store_true")
    run.add_argument("--authorize-final", action="append", default=None)
    run.set_defaults(func=cmd_run)

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("experiment_dir")
    evaluate.add_argument("--judgments", default=None)
    evaluate.add_argument("--qrels", default=None, help="score the same predictions against another qrels")
    evaluate.add_argument("--allow-legacy-judgments", action="store_true")
    evaluate.add_argument("--legacy-execution-sha256", default=None)
    evaluate.set_defaults(func=cmd_evaluate)

    agg = sub.add_parser("aggregate")
    agg.add_argument("experiment_dir")
    agg.set_defaults(func=cmd_aggregate)

    status = sub.add_parser("status")
    status.add_argument("experiment_dir")
    status.set_defaults(func=cmd_status)

    rescore_parser = sub.add_parser("rescore", help="score stored rankings against another qrels")
    rescore_parser.add_argument("--run", required=True)
    rescore_parser.add_argument("--qrels", required=True)
    rescore_parser.add_argument("--ks", default="5,10")
    rescore_parser.add_argument("--output", default=None)
    rescore_parser.set_defaults(func=cmd_rescore)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
