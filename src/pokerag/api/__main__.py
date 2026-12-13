"""Run the API with uvicorn: ``pokerag-api --variant B4 --port 8000``.

The default serves B4 with a 4-bit Qwen generator, so bge-m3, the reranker and
the generator fit together in 6 GB. ``--no-generator`` keeps the stub path for
UI work without a GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pokerag.api.app import DEFAULT_CONFIG, create_app
from pokerag.llm.config import load_ladder
from pokerag.llm.prompts import load_prompt_set
from pokerag.llm.qwen import QwenGenerator
from pokerag.api.engine import VariantEngine
from pokerag.core.logging import get_logger
from pokerag.retrieval.rerank import CrossEncoderReranker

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
    root = Path(args.ladder).resolve().parent.parent
    prompts = load_prompt_set(
        root / ladder.configs["B4"].system_prompt,
        root / ladder.configs["B4"].user_prompt,
    )
    base = QwenGenerator(
        ladder.base_model,
        ladder.sampling,
        prompts,
        use_evidence=False,
        device=args.device,
        load_in_4bit=args.load_in_4bit,
    )

    reranker = None
    if ladder.reranker is not None and any(
        ladder.configs[name].reranker for name in ("B3", "B4")
    ):
        reranker = CrossEncoderReranker(
            ladder.reranker, device=args.reranker_device or "cuda"
        )

    app = create_app(
        config_path=args.config,
        variant_name="B0-B4",
        variant_engine=None,
    )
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
