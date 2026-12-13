"""Shared execution pipeline used by the API, the offline runner and notebooks.

The retriever still owns dense, BM25, RRF and metadata filtering. This module
owns the orchestration above it: effective ladder configuration, query
planning, candidate deduplication, reranking, sufficiency retry, generator
composition, verification, citations and the execution trace.

Resource lifecycles stay at the caller: the API reuses one base model per
process, while the runner retrieves first, releases the retriever, then builds
the generator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from pokerag.core.hashing import sha256_file
from pokerag.llm.agent import AgenticGenerator
from pokerag.llm.base import Answer, Generator
from pokerag.llm.config import Ladder, Variant
from pokerag.llm.planner import plan_subqueries
from pokerag.llm.prompts import PromptSet, load_prompt_set, render_system
from pokerag.llm.qwen import QwenGenerator, build_messages, parse_answer
from pokerag.llm.sufficiency import TitleMatcher, evidence_sufficiency
from pokerag.llm.temporal import check_temporal
from pokerag.llm.trace import (
    AnswerTrace,
    CandidateRef,
    CitationRef,
    ExecutionTrace,
    RetrievalTrace,
    StageEvent,
    StageTiming,
    SufficiencyAttempt,
    ToolCallEvent,
    VerificationEvent,
)
from pokerag.llm.verify import QwenVerifier, VerifyingGenerator
from pokerag.retrieval.config import RetrievalConfig
from pokerag.retrieval.rerank import Reranker
from pokerag.retrieval.types import Hit

FILTER_VARIANTS = {"B3", "B4", "B5", "B6"}


class RetrieverLike(Protocol):
    index_version: str
    strategy: str

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        filters=None,
    ) -> list[Hit]: ...

    def close(self) -> None: ...


class EffectiveConfig(BaseModel):
    """Everything that decides how one variant executes."""

    model_config = ConfigDict(extra="forbid")

    variant: str
    canonical: bool
    overrides: dict = Field(default_factory=dict)
    model: dict
    reranker: dict | None = None
    prompts: dict
    sampling: dict
    adapter: dict | None = None
    device: str
    dtype: str
    quantization: str
    corpus: dict
    retrieval: dict
    retrieval_config: str | None = None
    sufficiency: dict | None = None
    verifier: dict | None = None
    tools: list[str] = Field(default_factory=list)
    tool_policy: dict
    planner: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    subqueries: tuple[str, ...]
    candidates: tuple[Hit, ...]
    hits: tuple[Hit, ...]
    sufficiency: float | None
    titles: tuple[str, ...]
    attempts: tuple[SufficiencyAttempt, ...]
    retried: bool
    filters: object | None
    trace: RetrievalTrace


@dataclass
class ExecutionResult:
    answer: Answer
    hits: tuple[Hit, ...]
    retrieval: RetrievalResult
    trace: ExecutionTrace


@dataclass
class PromptGenerator:
    """A generator view with one prompt set, backed by the shared model."""

    name: str
    base: QwenGenerator
    prompt_set: PromptSet
    use_evidence: bool

    @property
    def system_text(self) -> str:
        return render_system(self.prompt_set)

    def complete(self, messages: Sequence[dict[str, str]], max_new_tokens: int | None = None):
        return self.base.complete(messages, max_new_tokens=max_new_tokens)

    def messages(self, question: str, evidence: Sequence[Hit]) -> list[dict[str, str]]:
        return build_messages(
            self.prompt_set, question, evidence, use_evidence=self.use_evidence
        )

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer:
        completion = self.complete(self.messages(question, evidence))
        parsed = parse_answer(completion.text, evidence if self.use_evidence else [])
        return Answer(
            text=parsed.text,
            cited_chunk_ids=parsed.cited_chunk_ids,
            abstained=parsed.abstained,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            raw=completion.text,
        )


def _flag(variant_value: bool, override: bool | None) -> bool:
    return variant_value if override is None else override


def _applied(overrides: dict) -> dict:
    return {key: value for key, value in overrides.items() if value is not None}


def adapter_identity(
    variant: Variant, root: Path, seed: int
) -> tuple[str | None, dict | None]:
    if not variant.adapter.enabled or not variant.adapter.path:
        return None, None
    path = (root / variant.adapter.path.format(seed=seed)).resolve()
    if not path.exists():
        raise FileNotFoundError(f"adapter tidak ditemukan: {path}")
    weights = path / "adapter_model.safetensors"
    return str(path), {
        "enabled": True,
        "path": str(path),
        "seed": seed,
        "sha256": sha256_file(weights) if weights.exists() else None,
    }


def build_effective_config(
    *,
    ladder: Ladder,
    variant_name: str,
    retrieval: RetrievalConfig,
    root: Path,
    prompts: PromptSet,
    seed: int,
    device: str | None,
    load_in_4bit: bool,
    overrides: dict | None = None,
    index_version: str | None = None,
    reranker_device: str | None = None,
    retrieval_config_path: str | None = None,
) -> EffectiveConfig:
    variant = ladder.configs[variant_name]
    applied = _applied(overrides or {})
    index_cfg = retrieval.index_config()
    if load_in_4bit:
        applied.setdefault("load_in_4bit", True)
    if device is not None and device != ladder.base_model.device:
        applied.setdefault("device", device)
    if (
        reranker_device is not None
        and ladder.reranker is not None
        and reranker_device != ladder.reranker.device
    ):
        applied.setdefault("reranker_device", reranker_device)
    mode = applied.get("mode") or variant.retrieval.mode
    if mode not in ("off", "dense", "bm25", "hybrid"):
        raise ValueError(f"mode tidak dikenal: {mode}")
    uses_retrieval = mode != "off"
    rerank = _flag(variant.reranker, applied.get("rerank")) and uses_retrieval
    planner = _flag(variant.planner, applied.get("planner"))
    verifier = _flag(variant.verifier, applied.get("verifier"))
    sufficiency = _flag(variant.sufficiency, applied.get("sufficiency"))
    retry = sufficiency if applied.get("retry") is None else bool(applied["retry"])
    threshold = applied.get("sufficiency_threshold")
    if threshold is None:
        threshold = ladder.sufficiency.threshold if ladder.sufficiency else None
    if rerank and ladder.reranker is None:
        raise ValueError("config memakai reranker tetapi blok reranker tidak ada")
    if sufficiency and ladder.sufficiency is None:
        raise ValueError("config memakai sufficiency tetapi blok sufficiency tidak ada")

    candidate_k = (
        ladder.reranker.candidates
        if rerank and ladder.reranker is not None
        else variant.retrieval.top_k
    )
    adapter_path, adapter = adapter_identity(variant, root, seed)

    return EffectiveConfig(
        variant=variant_name,
        canonical=not applied,
        overrides=applied,
        model=ladder.base_model.model_dump(),
        reranker=(
            {
                **ladder.reranker.model_dump(),
                "candidates": ladder.reranker.candidates,
                "device": reranker_device or ladder.reranker.device,
                "dtype": ladder.reranker.dtype,
            }
            if ladder.reranker is not None and rerank
            else None
        ),
        prompts={
            "system": str(root / variant.system_prompt),
            "user": str(root / variant.user_prompt),
            "fewshot": str(root / variant.fewshot) if variant.fewshot else None,
            "system_sha256": prompts.system.sha256,
            "user_sha256": prompts.user.sha256,
            "fewshot_sha256": prompts.fewshot.sha256 if prompts.fewshot else None,
            "version": prompts.version,
        },
        sampling={**ladder.sampling.model_dump(), "seed": seed},
        adapter=adapter,
        device=device or ladder.base_model.device,
        dtype=ladder.base_model.dtype,
        quantization="4bit" if load_in_4bit else "fp16",
        corpus={
            "snapshot": index_cfg.snapshot,
            "index_version": index_version,
            "index_config": str(retrieval.index),
        },
        retrieval_config=retrieval_config_path,
        retrieval={
            "config": str(retrieval.index),
            "mode": mode,
            "strategy": variant.retrieval.strategy,
            "top_k": variant.retrieval.top_k,
            "candidate_k": candidate_k,
            "planner": planner,
            "filter_allowed": variant_name in FILTER_VARIANTS,
            "dense_search": "exact" if retrieval.dense_search.exact else "ann",
            "qdrant_mode": "server" if index_cfg.qdrant.url else "embedded",
            "qdrant_url": index_cfg.qdrant.url,
            "top_dense": retrieval.top_dense,
            "top_bm25": retrieval.top_bm25,
            "rrf_k": retrieval.rrf_k,
            "weights": dict(retrieval.weights),
        },
        sufficiency=(
            {
                "enabled": sufficiency,
                "threshold": threshold,
                "retry": retry,
                "retry_factor": ladder.sufficiency.retry_factor if ladder.sufficiency else None,
            }
            if sufficiency
            else {"enabled": False}
        ),
        verifier=(
            {
                "enabled": True,
                "max_repairs": ladder.verifier.max_repairs,
                "system_sha256": sha256_file(root / ladder.verifier.system_prompt),
                "user_sha256": sha256_file(root / ladder.verifier.user_prompt),
                "repair_sha256": sha256_file(root / ladder.verifier.repair_user_prompt),
            }
            if verifier and ladder.verifier is not None
            else {"enabled": False}
        ),
        tools=list(variant.tools),
        tool_policy=ladder.tool_policy.model_dump(),
        planner=planner,
    )


class RetrievalPipeline:
    def __init__(
        self,
        retriever_for: Callable[[str], RetrieverLike],
        reranker: Reranker | None = None,
        matcher: TitleMatcher | None = None,
    ) -> None:
        self._retriever_for = retriever_for
        self._reranker = reranker
        self._matcher = matcher

    def release(self) -> None:
        """Drop caller-owned retrieval dependencies before generator loading."""
        self._retriever_for = None
        self._reranker = None

    def plan(self, question: str, config: EffectiveConfig) -> tuple[str, ...]:
        return tuple(plan_subqueries(question) if config.planner else [question])

    def retrieve(
        self,
        question: str,
        config: EffectiveConfig,
        filters=None,
        *,
        query_id: str | None = None,
    ) -> RetrievalResult:
        mode = str(config.retrieval["mode"])
        strategy = str(config.retrieval["strategy"])
        top_k = int(config.retrieval["top_k"])
        candidate_k = int(config.retrieval["candidate_k"])
        retry_cfg = config.sufficiency or {"enabled": False}
        use_sufficiency = bool(retry_cfg.get("enabled")) and self._matcher is not None
        threshold = float(retry_cfg.get("threshold") or 0.6)
        retry = bool(retry_cfg.get("retry")) and int(retry_cfg.get("retry_factor") or 1) >= 2
        factor = int(retry_cfg.get("retry_factor") or 2)

        trace = RetrievalTrace(
            mode=mode,
            strategy=strategy,
            dense_search=str(config.retrieval.get("dense_search")),
            filters=filters.as_dict() if hasattr(filters, "as_dict") else None,
        )
        started = time.perf_counter()
        if mode == "off":
            trace.final_evidence = []
            trace.timing = StageTiming(duration_ms=round((time.perf_counter() - started) * 1000, 3))
            return RetrievalResult(
                subqueries=tuple(),
                candidates=tuple(),
                hits=tuple(),
                sufficiency=None,
                titles=tuple(),
                attempts=tuple(),
                retried=False,
                filters=filters,
                trace=trace,
            )

        subqueries = self.plan(question, config)
        retriever = self._retriever_for(strategy)
        search_kwargs = {"filters": filters} if filters is not None else {}
        candidates: list[Hit] = []
        seen: set[str] = set()
        for subquery in subqueries:
            for hit in retriever.search(
                subquery, mode=mode, top_k=candidate_k, **search_kwargs
            ):
                if hit.chunk_id not in seen:
                    seen.add(hit.chunk_id)
                    candidates.append(hit)

        reranked: list[Hit] | None = None
        if config.reranker is not None and self._reranker is not None:
            hits = self._reranker.rerank(question, candidates, top_k)
            reranked = list(hits)
        else:
            hits = candidates[:top_k]

        score: float | None = None
        titles: tuple[str, ...] = tuple()
        attempts: list[SufficiencyAttempt] = []
        retried = False
        if use_sufficiency:
            score, titles = evidence_sufficiency(hits, self._matcher, question=question)
            attempts.append(
                SufficiencyAttempt(
                    attempt=1, score=score, threshold=threshold, sufficient=score >= threshold
                )
            )
            if score < threshold and retry and config.reranker is not None and self._reranker is not None:
                seen_ids = {hit.chunk_id for hit in candidates}
                wider: list[Hit] = []
                for subquery in subqueries:
                    for hit in retriever.search(
                        subquery,
                        mode=mode,
                        top_k=int(candidate_k * factor),
                        **search_kwargs,
                    ):
                        if hit.chunk_id not in seen_ids:
                            seen_ids.add(hit.chunk_id)
                            wider.append(hit)
                retried = True
                if wider:
                    hits = self._reranker.rerank(question, candidates + wider, top_k)
                    score, titles = evidence_sufficiency(
                        hits, self._matcher, question=question
                    )
                    attempts.append(
                        SufficiencyAttempt(
                            attempt=2,
                            score=score,
                            threshold=threshold,
                            sufficient=score >= threshold,
                        )
                    )

        trace.subqueries = list(subqueries)
        trace.candidates = _candidate_refs(candidates)
        trace.reranked = _candidate_refs(reranked) if reranked is not None else None
        trace.final_evidence = _candidate_refs(hits)
        trace.sufficiency = score
        trace.titles = list(titles) if use_sufficiency else None
        trace.attempts = list(attempts) if use_sufficiency else None
        trace.retried = retried if use_sufficiency else None
        trace.timing = StageTiming(duration_ms=round((time.perf_counter() - started) * 1000, 3))

        return RetrievalResult(
            subqueries=subqueries,
            candidates=tuple(candidates),
            hits=tuple(hits),
            sufficiency=score,
            titles=titles,
            attempts=tuple(attempts),
            retried=retried,
            filters=filters,
            trace=trace,
        )


def pipeline_matcher(
    config: EffectiveConfig, retrieval: RetrievalConfig
) -> TitleMatcher | None:
    """Load the title matcher only when sufficiency is part of the variant."""
    if not (config.sufficiency and config.sufficiency.get("enabled")):
        return None
    return TitleMatcher.from_snapshot(retrieval.index_config().snapshot_dir)


def _candidate_refs(hits: Sequence[Hit] | None) -> list[CandidateRef] | None:
    if hits is None:
        return None
    return [
        CandidateRef(
            chunk_id=hit.chunk_id,
            score=float(hit.score),
            rank=index + 1,
            source=str(hit.source),
        )
        for index, hit in enumerate(hits)
    ]


class GeneratorFactory:
    def __init__(self, ladder: Ladder, root: Path) -> None:
        self._ladder = ladder
        self._root = root
        self._prompts: dict[str, PromptSet] = {}

    @property
    def ladder(self) -> Ladder:
        return self._ladder

    def prompt_set(self, variant_name: str) -> PromptSet:
        if variant_name not in self._prompts:
            variant = self._ladder.configs[variant_name]
            self._prompts[variant_name] = load_prompt_set(
                self._root / variant.system_prompt,
                self._root / variant.user_prompt,
                self._root / variant.fewshot if variant.fewshot else None,
            )
        return self._prompts[variant_name]

    def adapter_path(self, variant_name: str, seed: int) -> str | None:
        return adapter_identity(self._ladder.configs[variant_name], self._root, seed)[0]

    def build_base(
        self,
        config: EffectiveConfig,
        prompts: PromptSet,
        *,
        seed: int | None = None,
    ) -> tuple[QwenGenerator, str | None]:
        seed = config.sampling["seed"] if seed is None else seed
        adapter_path = config.adapter["path"] if config.adapter else None
        base = QwenGenerator(
            self._ladder.base_model,
            self._ladder.sampling,
            prompts,
            seed=seed,
            use_evidence=config.retrieval["mode"] != "off",
            device=config.device,
            load_in_4bit=config.quantization == "4bit",
            adapter_path=adapter_path,
        )
        return base, adapter_path

    def wrap(
        self,
        base_model: QwenGenerator,
        config: EffectiveConfig,
        prompts: PromptSet,
        *,
        tool_registry=None,
    ) -> Generator:
        answerer: object = PromptGenerator(
            name=config.variant,
            base=base_model,
            prompt_set=prompts,
            use_evidence=config.retrieval["mode"] != "off",
        )
        if config.tools:
            if tool_registry is None:
                raise ValueError("variant memakai tools tetapi registry tidak diberikan")
            answerer = AgenticGenerator(
                answerer,  # type: ignore[arg-type]
                tool_registry,
                max_calls=self._ladder.tool_policy.max_calls,
                temporal_checker=check_temporal,
            )
        if config.verifier and config.verifier.get("enabled"):
            if self._ladder.verifier is None:
                raise ValueError("config memakai verifier tetapi blok verifier tidak ada")
            verifier = QwenVerifier(
                base_model,
                (self._root / self._ladder.verifier.system_prompt).read_text(encoding="utf-8"),
                (self._root / self._ladder.verifier.user_prompt).read_text(encoding="utf-8"),
            )
            answerer = VerifyingGenerator(
                answerer,  # type: ignore[arg-type]
                verifier,
                system_prompt=render_system(prompts),
                repair_template=(
                    self._root / self._ladder.verifier.repair_user_prompt
                ).read_text(encoding="utf-8"),
                max_repairs=config.verifier["max_repairs"],
                temporal_checker=check_temporal if config.tools else None,
            )
        return answerer  # type: ignore[return-value]


class CitationBuilder:
    @staticmethod
    def retrieved(hits: Sequence[Hit]) -> tuple[CitationRef, ...]:
        return tuple(
            CitationRef(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                char_start=hit.char_start,
                char_end=hit.char_end,
            )
            for hit in hits
        )

    @staticmethod
    def model_citations(
        answer: Answer, hits: Sequence[Hit]
    ) -> tuple[CitationRef, ...]:
        by_id = {hit.chunk_id: hit for hit in hits}
        refs: list[CitationRef] = []
        for chunk_id in answer.cited_chunk_ids:
            hit = by_id.get(chunk_id)
            if hit is not None:
                refs.append(
                    CitationRef(
                        chunk_id=hit.chunk_id,
                        doc_id=hit.doc_id,
                        char_start=hit.char_start,
                        char_end=hit.char_end,
                    )
                )
        return tuple(refs)

    @staticmethod
    def display_fallback(
        answer: Answer, hits: Sequence[Hit], *, enabled: bool
    ) -> tuple[CitationRef, ...]:
        model = CitationBuilder.model_citations(answer, hits)
        if model or not enabled or not hits:
            return model
        return CitationBuilder.retrieved(hits[:1])

    @staticmethod
    def manifest_projection(
        answer: Answer, hits: Sequence[Hit]
    ) -> list[dict]:
        return [
            {
                "chunkId": ref.chunk_id,
                "docId": ref.doc_id,
                "charStart": ref.char_start,
                "charEnd": ref.char_end,
            }
            for ref in CitationBuilder.model_citations(answer, hits)
        ]


class ExecutionPipeline:
    def __init__(self, retrieval: RetrievalPipeline, generators: GeneratorFactory) -> None:
        self.retrieval = retrieval
        self.generators = generators

    def release_retrieval(self) -> None:
        self.retrieval.release()

    def new_trace(
        self,
        config: EffectiveConfig,
        *,
        run_id: str | None = None,
        query_id: str | None = None,
    ) -> ExecutionTrace:
        return ExecutionTrace(
            run_id=run_id,
            query_id=query_id,
            variant=config.variant,
            canonical=config.canonical,
            effective_config=config.model_dump(),
        )

    def retrieve_stage(
        self,
        question: str,
        config: EffectiveConfig,
        *,
        filters=None,
        trace: ExecutionTrace | None = None,
        query_id: str | None = None,
    ) -> tuple[RetrievalResult, ExecutionTrace]:
        trace = trace or self.new_trace(config, query_id=query_id)
        started = time.perf_counter()
        result = self.retrieval.retrieve(question, config, filters, query_id=query_id)
        mode = str(config.retrieval["mode"])
        trace.stages.append(
            StageEvent(
                name="planning",
                status="completed" if config.planner and mode != "off" else "skipped",
                timing=StageTiming(),
            )
        )
        trace.stages.append(
            StageEvent(
                name="retrieval",
                status="skipped" if mode == "off" else "completed",
                timing=StageTiming(
                    duration_ms=round((time.perf_counter() - started) * 1000, 3)
                ),
            )
        )
        if config.sufficiency and config.sufficiency.get("enabled"):
            trace.stages.append(
                StageEvent(
                    name="sufficiency",
                    status="completed" if result.sufficiency is not None else "not_recorded",
                    timing=StageTiming(),
                )
            )
        else:
            trace.stages.append(StageEvent(name="sufficiency", status="skipped"))
        trace.retrieval = result.trace
        return result, trace

    def generate_stage(
        self,
        question: str,
        result: RetrievalResult,
        generator: Generator,
        config: EffectiveConfig,
        *,
        trace: ExecutionTrace | None = None,
        query_id: str | None = None,
    ) -> tuple[Answer, ExecutionTrace]:
        trace = trace or self.new_trace(config, query_id=query_id)
        if trace.retrieval is None:
            trace.retrieval = result.trace
        started = time.perf_counter()
        answer = generator.generate(question, result.hits)
        duration = round((time.perf_counter() - started) * 1000, 3)

        trace.answer = AnswerTrace(
            generator=str(getattr(generator, "name", None)) or None,
            text=answer.text,
            abstained=answer.abstained,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            repairs=answer.repairs,
            verified=answer.verified,
        )
        trace.usage = {
            "prompt_tokens": answer.prompt_tokens,
            "completion_tokens": answer.completion_tokens,
        }
        trace.stages.append(
            StageEvent(name="generation", status="completed", timing=StageTiming(duration_ms=duration))
        )
        if config.tools:
            trace.tool_calls = [
                ToolCallEvent(
                    tool=str(item.get("tool")),
                    arguments=dict(item.get("arguments") or {}),
                    authorized=item.get("authorized"),
                    ok=item.get("ok"),
                    elapsed_ms=item.get("elapsed_ms"),
                    error=item.get("error"),
                )
                for item in answer.tool_trace
            ]
            trace.stages.append(StageEvent(name="tools", status="completed"))
        else:
            trace.stages.append(StageEvent(name="tools", status="skipped"))
        trace.authorization = answer.authorization_summary
        trace.temporal = answer.temporal
        if config.verifier and config.verifier.get("enabled"):
            verdict = answer.verification or {}
            trace.verification = VerificationEvent(
                supported=verdict.get("supported", answer.verified),
                tool_consistent=verdict.get("tool_consistent"),
                llm_supported=verdict.get("llm_supported"),
                reason=verdict.get("reason"),
                repairs=answer.repairs,
            )
            trace.stages.append(
                StageEvent(
                    name="verification",
                    status="completed" if answer.verified is not None else "not_recorded",
                )
            )
        else:
            trace.stages.append(StageEvent(name="verification", status="skipped"))

        trace.citations = list(CitationBuilder.model_citations(answer, result.hits))
        trace.stages.append(StageEvent(name="citations", status="completed"))
        trace.status = "abstained" if answer.abstained else "ok"
        return answer, trace

    def run(
        self,
        question: str,
        config: EffectiveConfig,
        generator: Generator,
        *,
        filters=None,
        trace: ExecutionTrace | None = None,
        query_id: str | None = None,
    ) -> ExecutionResult:
        result, trace = self.retrieve_stage(
            question, config, filters=filters, trace=trace, query_id=query_id
        )
        answer, trace = self.generate_stage(
            question, result, generator, config, trace=trace, query_id=query_id
        )
        return ExecutionResult(answer=answer, hits=result.hits, retrieval=result, trace=trace)
