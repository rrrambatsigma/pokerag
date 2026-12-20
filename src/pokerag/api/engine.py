"""Per-request variant switching for the demo API.

One Qwen model is loaded once. ``VariantEngine`` caches prompt sets and
generators per variant, and delegates retrieval, sufficiency, generation and
tracing to the shared execution pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

from pokerag.llm.base import Answer
from pokerag.llm.config import Ladder
from pokerag.llm.execution import (
    EffectiveConfig,
    ExecutionPipeline,
    ExecutionResult,
    GeneratorFactory,
    RetrievalPipeline,
    build_effective_config,
)
from pokerag.llm.qwen import QwenGenerator
from pokerag.llm.sufficiency import TitleMatcher
from pokerag.llm.trace_recorder import TraceRecorder
from pokerag.retrieval.config import RetrievalConfig
from pokerag.retrieval.types import Hit

DEMO_VARIANTS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")


class RetrieverLike(Protocol):
    index_version: str

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        filters=None,
    ) -> list[Hit]: ...


class VariantEngine:
    def __init__(
        self,
        *,
        ladder: Ladder,
        root: Path,
        retrieval: RetrievalConfig,
        base: QwenGenerator,
        retriever_for: Callable[[str], RetrieverLike],
        reranker,
        tool_registry=None,
        seed: int | None = None,
        load_in_4bit: bool = False,
        reranker_device: str | None = None,
        device: str | None = None,
    ) -> None:
        self._ladder = ladder
        self._root = root
        self._retrieval = retrieval
        self._base = base
        self._retriever_for = retriever_for
        self._reranker = reranker
        self._tool_registry = tool_registry
        self._seed = seed if seed is not None else ladder.sampling.seeds[0]
        self._load_in_4bit = load_in_4bit
        self._reranker_device = reranker_device
        self._device = device
        self._factory = GeneratorFactory(ladder, root)
        self._generators: dict[str, object] = {}
        self._configs: dict[tuple[str, str | None], EffectiveConfig] = {}
        self._matcher: TitleMatcher | None = None

    def variant_names(self) -> tuple[str, ...]:
        return tuple(name for name in DEMO_VARIANTS if not self._ladder.configs[name].adapter.enabled or getattr(self._base, '_has_adapter', False))

    def _variant(self, name: str):
        if name not in self.variant_names():
            raise ValueError(f"variant demo tidak dikenal: {name}")
        return self._ladder.configs[name]

    def _generator(self, name: str):
        if name not in self._generators:
            self._generators[name] = self._factory.wrap(
                self._base,
                self._config(name),
                self._factory.prompt_set(name),
                tool_registry=self._tool_registry,
            )
        return self._generators[name]

    def _config(self, name: str) -> EffectiveConfig:
        index_version = getattr(self._retriever_for(self._variant(name).retrieval.strategy), "index_version", None)
        key = (name, index_version)
        if key not in self._configs:
            self._configs[key] = build_effective_config(
                ladder=self._ladder,
                variant_name=name,
                retrieval=self._retrieval,
                root=self._root,
                prompts=self._factory.prompt_set(name),
                seed=self._seed,
                device=self._device,
                load_in_4bit=self._load_in_4bit,
                index_version=index_version,
                reranker_device=self._reranker_device,
            )
        return self._configs[key]

    def _pipeline(self) -> ExecutionPipeline:
        return ExecutionPipeline(
            RetrievalPipeline(self._retriever_for, self._reranker, self._matcher),
            self._factory,
        )

    def set_snapshot(self, snapshot_dir: Path) -> None:
        self._matcher = TitleMatcher.from_snapshot(snapshot_dir)

    def retrieve(self, name: str, question: str, filters=None) -> list[Hit]:
        result, _ = self._pipeline().retrieve_stage(
            question, self._config(name), filters=filters
        )
        return list(result.hits)

    def effective_config(self, name: str):
        return self._config(name)

    def start_trace(self, name: str, query_id: str | None = None) -> TraceRecorder:
        config = self._config(name)
        return TraceRecorder(
            variant=config.variant,
            canonical=config.canonical,
            effective_config=config.model_dump(),
            query_id=query_id,
        )

    def execute(
        self, name: str, question: str, filters=None, recorder: TraceRecorder | None = None
    ) -> ExecutionResult:
        return self._pipeline().run(
            question,
            self._config(name),
            self._generator(name),
            filters=filters,
            recorder=recorder,
        )

    def answer(
        self, name: str, question: str, filters=None
    ) -> tuple[Answer, list[Hit]]:
        result = self.execute(name, question, filters)
        return result.answer, list(result.hits)
