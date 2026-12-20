"""Run the API with uvicorn: ``pokerag-api --variant B4 --port 8000``.

The default serves B4 with a 4-bit Qwen generator, so bge-m3, the reranker and
the generator fit together in 6 GB. ``--no-generator`` keeps the stub path for
UI work without a GPU. B0-B4 and B6 share one model through ``VariantEngine``
and can be switched per request; B5 always runs as one pinned SFT variant with
its adapter. Pass ``--pinned`` to serve exactly one variant (B6 included)
without the dynamic engine, matching the pre-inspector behavior.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pokerag.api.app import DEFAULT_CONFIG, create_app
from pokerag.api.engine import DEMO_VARIANTS, VariantEngine
from pokerag.core.logging import get_logger
from pokerag.llm.config import load_ladder
from pokerag.llm.execution import GeneratorFactory, build_effective_config
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.rerank import CrossEncoderReranker
from pokerag.tools.catalog import load_document_catalog
from pokerag.tools.registry import build_registry

DEFAULT_LADDER = "configs/ladder.cumulative.yaml"
DEFAULT_SERVE_CONFIG = "configs/retrieval.serve.yaml"
LOGGER = get_logger("pokerag.api")


def build_app(args: argparse.Namespace):
    if args.no_generator:
        return create_app(config_path=args.config, ladder_path=args.ladder)

    ladder = load_ladder(args.ladder)
    ladder.require_pinned()
    if args.variant not in ladder.configs:
        raise SystemExit(f"variant tidak dikenal: {args.variant}")
    variant = ladder.configs[args.variant]
    root = Path(args.ladder).resolve().parent.parent
    seed = ladder.sampling.seeds[0]

    factory = GeneratorFactory(ladder, root)
    prompts = factory.prompt_set(args.variant)
    retrieval_cfg = load_retrieval_config(Path(args.config))
    config = build_effective_config(
        ladder=ladder,
        variant_name=args.variant,
        retrieval=retrieval_cfg,
        root=root,
        prompts=prompts,
        seed=seed,
        device=args.device,
        load_in_4bit=args.load_in_4bit,
        reranker_device=(
            args.reranker_device if ladder.reranker is not None else None
        ),
        retrieval_config_path=args.config,
    )
    try:
        load_config = config
        if not args.pinned and not config.adapter:
            try:
                load_config = build_effective_config(ladder=ladder, variant_name='B5', retrieval=retrieval_cfg, root=root, prompts=factory.prompt_set('B5'), seed=seed, device=args.device, load_in_4bit=args.load_in_4bit, reranker_device=args.reranker_device)
            except FileNotFoundError:
                LOGGER.warning('PEFT adapter unavailable; adapter variants disabled')
        base, _adapter_path = factory.build_base(load_config, prompts)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error

    tool_registry = None
    tool_variants = [
        name for name, item in ladder.configs.items() if item.tools
    ]
    if tool_variants:
        catalog = load_document_catalog(retrieval_cfg.index_config())
        tool_registry = build_registry(
            catalog,
            ladder.configs[tool_variants[0]].tools,
            max_output_chars=ladder.tool_policy.max_output_chars,
            timeout_seconds=ladder.tool_policy.timeout_seconds,
        )
    generator = factory.wrap(
        base,
        config,
        prompts,
        tool_registry=tool_registry if variant.tools else None,
    )
    if variant.tools:
        generator.name = "qwen-b6-verified"

    reranker = None
    if ladder.reranker is not None and any(
        ladder.configs[name].reranker for name in ("B3", "B4")
    ):
        reranker = CrossEncoderReranker(
            ladder.reranker, device=args.reranker_device or "cuda"
        )

    app = create_app(
        config_path=args.config,
        generator=generator,
        reranker=reranker,
        planner=variant.planner,
        variant_name=args.variant,
        ladder=ladder,
        ladder_path=args.ladder,
        device=args.device,
        load_in_4bit=args.load_in_4bit,
        reranker_device=(
            args.reranker_device if ladder.reranker is not None else None
        ),
        tools=variant.tools,
        temporal=bool(variant.tools),
        filter_enabled=args.variant in {"B3", "B4", "B5", "B6"},
        retrieval_enabled=variant.retrieval.mode != "off",
        sufficiency=variant.sufficiency,
        retrieval_retry=variant.sufficiency,
        sufficiency_threshold=(
            ladder.sufficiency.threshold if ladder.sufficiency else 0.6
        ),
        sufficiency_retry_factor=(
            ladder.sufficiency.retry_factor if ladder.sufficiency else 2
        ),
    )

    if args.variant in DEMO_VARIANTS and not args.pinned:
        engine = VariantEngine(
            ladder=ladder,
            root=root,
            retrieval=app.state.cfg,
            base=base,
            retriever_for=app.state.pool.get,
            reranker=reranker,
            tool_registry=tool_registry,
            seed=seed,
            load_in_4bit=args.load_in_4bit,
            reranker_device=(
                args.reranker_device if ladder.reranker is not None else None
            ),
            device=args.device,
        )
        engine.set_snapshot(app.state.cfg.index_config().snapshot_dir)
        app.state.variant_engine = engine
    app.state.reranker = reranker

    retriever = app.state.pool.get(ladder.configs["B4"].retrieval.strategy)
    retriever.search("warmup", mode=ladder.configs["B4"].retrieval.mode, top_k=1)
    LOGGER.info("retrieval warmup selesai")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerag-api", description=__doc__)
    parser.add_argument("--config", default=DEFAULT_SERVE_CONFIG)
    parser.add_argument("--ladder", default=DEFAULT_LADDER)
    parser.add_argument("--variant", default="B4", help="B0 sampai B6")
    parser.add_argument(
        "--pinned",
        action="store_true",
        help=(
            "sajikan satu varian pinned tanpa engine dinamis; B6 memakai "
            "jalur pinned lama, B5 selalu pinned"
        ),
    )
    parser.add_argument("--no-generator", action="store_true", help="pakai stub")
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="4-bit NF4 untuk Qwen (default: fp16)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--reranker-device",
        default="cuda",
        help="cuda (default) atau cpu",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
