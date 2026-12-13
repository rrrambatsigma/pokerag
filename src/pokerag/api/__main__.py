"""Run the API with uvicorn: ``pokerag-api --variant B4 --port 8000``.

The default serves B4 with a 4-bit Qwen generator, so bge-m3, the reranker and
the generator fit together in 6 GB. ``--no-generator`` keeps the stub path for
UI work without a GPU. B0-B4 share one model through ``VariantEngine``; B5-B6
use a single pinned variant with adapter or tool support.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pokerag.api.app import DEFAULT_CONFIG, create_app
from pokerag.api.engine import DEMO_VARIANTS, VariantEngine
from pokerag.core.logging import get_logger
from pokerag.llm.agent import AgenticGenerator
from pokerag.llm.config import load_ladder
from pokerag.llm.prompts import load_prompt_set
from pokerag.llm.qwen import QwenGenerator
from pokerag.llm.temporal import check_temporal
from pokerag.llm.verify import QwenVerifier, VerifyingGenerator
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.rerank import CrossEncoderReranker
from pokerag.tools.catalog import load_document_catalog
from pokerag.tools.registry import build_registry

DEFAULT_LADDER = "configs/ladder.yaml"
DEFAULT_SERVE_CONFIG = "configs/retrieval.serve.yaml"
LOGGER = get_logger("pokerag.api")


def build_app(args: argparse.Namespace):
    if args.no_generator:
        return create_app(config_path=args.config)

    ladder = load_ladder(args.ladder)
    ladder.require_pinned()
    if args.variant not in ladder.configs:
        raise SystemExit(f"variant tidak dikenal: {args.variant}")
    variant = ladder.configs[args.variant]
    root = Path(args.ladder).resolve().parent.parent

    prompts = load_prompt_set(
        root / variant.system_prompt,
        root / variant.user_prompt,
        root / variant.fewshot if variant.fewshot else None,
    )
    adapter_path: str | None = None
    if variant.adapter.enabled and variant.adapter.path:
        candidate = (
            root / variant.adapter.path.format(seed=ladder.sampling.seeds[0])
        ).resolve()
        if not candidate.exists():
            raise SystemExit(f"adapter tidak ditemukan: {candidate}")
        adapter_path = str(candidate)

    base = QwenGenerator(
        ladder.base_model,
        ladder.sampling,
        prompts,
        use_evidence=variant.retrieval.mode != "off",
        device=args.device,
        load_in_4bit=args.load_in_4bit,
        adapter_path=adapter_path,
    )

    generator = base
    if variant.tools:
        index_cfg = load_retrieval_config(Path(args.config)).index_config()
        catalog = load_document_catalog(index_cfg)
        registry = build_registry(
            catalog,
            variant.tools,
            max_output_chars=ladder.tool_policy.max_output_chars,
            timeout_seconds=ladder.tool_policy.timeout_seconds,
        )
        generator = AgenticGenerator(
            base,
            registry,
            max_calls=ladder.tool_policy.max_calls,
            temporal_checker=check_temporal,
        )
    if variant.verifier:
        if ladder.verifier is None:
            raise SystemExit("config memakai verifier tetapi blok verifier tidak ada")
        verifier = QwenVerifier(
            base,
            (root / ladder.verifier.system_prompt).read_text(encoding="utf-8"),
            (root / ladder.verifier.user_prompt).read_text(encoding="utf-8"),
        )
        generator = VerifyingGenerator(
            generator,
            verifier,
            system_prompt=base.system_text,
            repair_template=(root / ladder.verifier.repair_user_prompt).read_text(
                encoding="utf-8"
            ),
            max_repairs=ladder.verifier.max_repairs,
            temporal_checker=check_temporal if variant.tools else None,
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

    if args.variant in DEMO_VARIANTS:
        engine = VariantEngine(
            ladder=ladder,
            root=root,
            base=base,
            retriever_for=app.state.pool.get,
            reranker=reranker,
        )
        engine.set_snapshot(app.state.cfg.index_config().snapshot_dir)
        app.state.variant_engine = engine
    app.state.reranker = reranker

    # Warm the fixed index used by B2-B4 so the first chat does not pay for it.
    retriever = app.state.pool.get(ladder.configs["B4"].retrieval.strategy)
    retriever.search("warmup", mode=ladder.configs["B4"].retrieval.mode, top_k=1)
    LOGGER.info("retrieval warmup selesai")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerag-api", description=__doc__)
    parser.add_argument("--config", default=DEFAULT_SERVE_CONFIG)
    parser.add_argument("--ladder", default=DEFAULT_LADDER)
    parser.add_argument("--variant", default="B4", help="B0 sampai B6")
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
