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

import inspect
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
from pokerag.retrieval.observer import RerankObservation, RetrievalObserver, SubqueryObservation
from pokerag.llm.trace_recorder import (
    TraceRecorder,
    call_scope,
    current_parent,
    current_recorder,
    parent_scope,
    trace_scope,
)
from pokerag.llm.trace import (
    AnswerTrace,
    CandidateTrace,
    CitationsDetail,
    CandidateRef,
    CitationRef,
    ExecutionTrace,
    RetrievalAttemptTrace,
    RetrievalTrace,
    RerankTrace,
    StageEvent,
    StageTiming,
    SufficiencyAttempt,
    SubqueryTrace,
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
    ladder_conformity: str = "conforming"
    research_protocol: str = "not_assessed"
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
    use_adapter: bool = True

    @property
    def system_text(self) -> str:
        return render_system(self.prompt_set)

    def complete(self, messages: Sequence[dict[str, str]], max_new_tokens: int | None = None):
        return self.base.complete(messages, max_new_tokens=max_new_tokens, use_adapter=self.use_adapter)

    def messages(self, question: str, evidence: Sequence[Hit]) -> list[dict[str, str]]:
        return build_messages(
            self.prompt_set, question, evidence, use_evidence=self.use_evidence
        )

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer:
        messages = self.messages(question, evidence)
        with call_scope("initial_generation"):
            completion = self.complete(messages)
        parsed = parse_answer(completion.text, evidence if self.use_evidence else [])
        recorder = current_recorder()
        if recorder is not None:
            recorder.parse(
                completion.call_id,
                parsed.parse_mode,
                {
                    "answer": parsed.text,
                    "citations": list(parsed.cited_chunk_ids),
                    "abstain": parsed.abstained,
                },
            )
        return Answer(
            text=parsed.text,
            cited_chunk_ids=parsed.cited_chunk_ids,
            abstained=parsed.abstained,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            raw=completion.text,
            parse_mode=parsed.parse_mode,
            call_id=completion.call_id,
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
    research_protocol: str = "not_assessed",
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
    strategy = str(applied.get("strategy") or variant.retrieval.strategy)
    top_k = int(applied.get("top_k") or variant.retrieval.top_k)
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

    candidate_k = int(
        applied.get("candidate_k")
        or (
            ladder.reranker.candidates
            if rerank and ladder.reranker is not None
            else top_k
        )
    )
    if candidate_k < top_k:
        raise ValueError("candidate_k tidak boleh lebih kecil dari top_k")
    tools = list(variant.tools)
    if applied.get("tools") is False:
        tools = []
    elif applied.get("tools") is True and not tools:
        raise ValueError(f"{variant_name} tidak punya tool untuk diaktifkan")
    adapter_path, adapter = adapter_identity(variant, root, seed)

    return EffectiveConfig(
        variant=variant_name,
        canonical=not applied,
        ladder_conformity="conforming" if not applied else "overridden",
        research_protocol=research_protocol,
        overrides=applied,
        model=ladder.base_model.model_dump(),
        reranker=(
            {
                **ladder.reranker.model_dump(),
                "candidates": ladder.reranker.candidates,
                "device": reranker_device or ladder.reranker.device,
                "dtype": (
                    "float32"
                    if str(reranker_device or ladder.reranker.device).startswith("cpu")
                    else ladder.reranker.dtype
                ),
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
            "strategy": strategy,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "planner": planner,
            "filter_allowed": variant_name in FILTER_VARIANTS,
            "dense_search": "exact" if retrieval.dense_search.exact else "ann",
            "qdrant_mode": "server" if index_cfg.qdrant.url else "embedded",
            "qdrant_url": index_cfg.qdrant.url,
            "index_config_sha256": sha256_file(Path(retrieval.index)),
            "retrieval_config_sha256": (
                sha256_file(Path(retrieval_config_path))
                if retrieval_config_path is not None
                else None
            ),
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
                **({"remote": ladder.verifier.remote.model_dump()} if ladder.verifier.remote is not None else {}),
            }
            if verifier and ladder.verifier is not None
            else {"enabled": False}
        ),
        tools=tools,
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
        recorder=None,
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
            attempt = RetrievalAttemptTrace(
                attempt_id="ret-none",
                attempt=1,
                reason="initial",
                requested_candidates=0,
                final_evidence=[],
                timing=trace.timing,
            )
            if recorder is not None:
                recorder.retrieval_attempt(attempt)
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
        first_event = (
            recorder.begin("retrieval_attempt", parent_id=current_parent())
            if recorder is not None
            else None
        )
        retriever = self._retriever_for(strategy)
        search_kwargs = {"filters": filters} if filters is not None else {}
        attempt_started = time.perf_counter()

        observe = recorder is not None
        try:
            subquery_traces, candidates, dropped = self._collect(
                subqueries,
                mode,
                candidate_k,
                search_kwargs,
                retriever,
                config,
                attempt=1,
                observe=observe,
            )
            dedup_kept = len(candidates)
            dedup_dropped = len(dropped)
            rerank_trace = None
            reranked_hits = None
            if config.reranker is not None and self._reranker is not None:
                rerank_trace = self._rerank(
                    question, candidates, top_k, attempt=1, initial=True, observe=observe
                )
                hits = self._last_reranked
                reranked_hits = list(hits)
            else:
                hits = candidates[:top_k]

            score: float | None = None
            titles: tuple[str, ...] = tuple()
            attempts: list[SufficiencyAttempt] = []
            retried = False
            retry_new: list[str] = []
            pending_second = None
            if use_sufficiency:
                score, titles = evidence_sufficiency(
                    hits, self._matcher, question=question
                )
                attempts.append(
                    SufficiencyAttempt(
                        attempt=1,
                        score=score,
                        threshold=threshold,
                        sufficient=score >= threshold,
                    )
                )

            first = RetrievalAttemptTrace(
                attempt_id="ret-1",
                attempt=1,
                reason="initial",
                requested_candidates=candidate_k,
                subqueries=subquery_traces,
                dedup_kept=dedup_kept,
                dedup_dropped=dedup_dropped,
                dedup_dropped_ids=dropped,
                rerank=rerank_trace,
                sufficiency=score,
                titles=list(titles) if use_sufficiency else None,
                threshold=threshold if use_sufficiency else None,
                retry_triggered=False,
                final_evidence=_candidate_trace(hits),
                timing=StageTiming(
                    duration_ms=round((time.perf_counter() - attempt_started) * 1000, 3)
                ),
            )
        except Exception as error:
            if recorder is not None and first_event is not None:
                recorder.end(first_event, status="error", detail=str(error))
            raise

        if recorder is not None and first_event is not None:
            recorder.end(first_event, detail=first.attempt_id)

        if (
            use_sufficiency
            and score is not None
            and score < threshold
            and retry
            and config.reranker is not None
            and self._reranker is not None
        ):
            retried = True
            retry_event = (
                recorder.begin("retrieval_attempt", parent_id=current_parent())
                if recorder is not None
                else None
            )
            retry_started = time.perf_counter()
            try:
                retry_traces, wider, retry_dropped = self._collect(
                    subqueries,
                    mode,
                    int(candidate_k * factor),
                    search_kwargs,
                    retriever,
                    config,
                    known_ids={hit.chunk_id for hit in candidates},
                    attempt=2,
                    observe=observe,
                )
                retry_new = [hit.chunk_id for hit in wider]
                retry_hits = None
                retry_rerank = None
                if wider:
                    combined = list(candidates) + list(wider)
                    retry_rerank = self._rerank(
                        question,
                        combined,
                        top_k,
                        attempt=2,
                        initial=False,
                        observe=observe,
                    )
                    hits = self._last_reranked
                    retry_hits = list(hits)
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
                second = RetrievalAttemptTrace(
                    attempt_id="ret-2",
                    attempt=2,
                    reason="retry",
                    requested_candidates=int(candidate_k * factor),
                    subqueries=retry_traces,
                    dedup_kept=len(wider),
                    dedup_dropped=len(retry_dropped),
                    dedup_dropped_ids=retry_dropped,
                    rerank=retry_rerank,
                    sufficiency=score if wider else None,
                    titles=list(titles) if wider and use_sufficiency else None,
                    threshold=threshold if use_sufficiency else None,
                    retry_triggered=False,
                    retry_new_candidates=retry_new,
                    final_evidence=_candidate_trace(retry_hits if retry_hits else hits),
                    timing=StageTiming(
                        duration_ms=round((time.perf_counter() - retry_started) * 1000, 3)
                    ),
                )
            except Exception as error:
                if recorder is not None and retry_event is not None:
                    recorder.end(retry_event, status="error", detail=str(error))
                raise
            if recorder is not None and retry_event is not None:
                recorder.end(retry_event, detail=second.attempt_id)
            first.retry_triggered = True
            pending_second = second
        elif use_sufficiency:
            first.retry_triggered = False
            first.retry_new_candidates = []

        if recorder is not None:
            recorder.retrieval_attempt(first)
            if pending_second is not None:
                recorder.retrieval_attempt(pending_second)

        trace.subqueries = list(subqueries)
        trace.candidates = _candidate_refs(candidates)
        trace.reranked = _candidate_refs(reranked_hits) if reranked_hits is not None else None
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

    def _collect(
        self,
        subqueries,
        mode,
        top_k,
        search_kwargs,
        retriever,
        config,
        known_ids=None,
        attempt: int = 1,
        observe: bool = False,
    ) -> tuple[list[SubqueryTrace], list[Hit], list[str]]:
        traces: list[SubqueryTrace] = []
        candidates: list[Hit] = []
        dropped: list[str] = []
        seen = set(known_ids or ())
        for index, subquery in enumerate(subqueries):
            observer = RetrievalObserver(subquery) if observe else None
            started = time.perf_counter()
            if observe and _accepts(retriever.search, "observer"):
                hits = retriever.search(
                    subquery,
                    mode=mode,
                    top_k=top_k,
                    observer=observer,
                    **search_kwargs,
                )
            else:
                hits = retriever.search(
                    subquery, mode=mode, top_k=top_k, **search_kwargs
                )
            if observer is not None:
                traces.append(
                    self._subquery_trace(
                        observer.data,
                        index,
                        round((time.perf_counter() - started) * 1000, 3),
                        config,
                        attempt,
                    )
                )
            for hit in hits:
                if hit.chunk_id in seen:
                    dropped.append(hit.chunk_id)
                    continue
                seen.add(hit.chunk_id)
                candidates.append(hit)
        return traces, candidates, dropped

    def _subquery_trace(
        self,
        data: SubqueryObservation,
        index: int,
        duration_ms: float,
        config,
        attempt: int = 1,
    ) -> SubqueryTrace:
        def source(raw):
            if raw is None:
                return None
            return {
                "requested": raw.requested,
                "actual": len(raw.hits),
                "hits": [
                    {
                        "chunk_id": hit.chunk_id,
                        "score": float(hit.score),
                        "rank": rank,
                    }
                    for rank, hit in enumerate(raw.hits, start=1)
                ],
            }

        def filtered(observation):
            if observation is None:
                return None
            after_ids = {hit.chunk_id for hit in observation.after}
            removed = [
                hit.chunk_id for hit in observation.before if hit.chunk_id not in after_ids
            ]
            return {
                "kept": len(observation.after),
                "removed": len(removed),
                "removed_ids": removed,
                "post_filter_ranks": [
                    {
                        "chunk_id": hit.chunk_id,
                        "score": float(hit.score),
                        "rank": rank,
                    }
                    for rank, hit in enumerate(observation.after, start=1)
                ],
            }

        fused_full = None
        if data.fused_full is not None:
            k = config.retrieval["rrf_k"] if "rrf_k" in config.retrieval else 0
            weights = config.retrieval.get("weights") or {}
            fused_full = []
            for item in data.fused_full:
                contributions = {
                    label: float(weights.get(label, 1.0)) / (k + rank)
                    for label, rank in item.ranks.items()
                }
                fused_full.append(
                    {
                        "chunk_id": item.chunk_id,
                        "score": float(item.score),
                        "rank": len(fused_full) + 1,
                        "contributions": contributions,
                    }
                )
        fused_selected = None
        if data.fused_selected is not None:
            fused_selected = [
                {
                    "chunk_id": item.chunk_id,
                    "score": float(item.score),
                    "rank": rank,
                }
                for rank, item in enumerate(data.fused_selected, start=1)
            ]

        return SubqueryTrace.model_validate(
            {
                "subquery_id": f"sq-{attempt}-{index + 1}",
                "text": data.text,
                "dense": source(data.dense),
                "bm25": source(data.bm25),
                "dense_filter": filtered(data.dense_filter),
                "bm25_filter": filtered(data.bm25_filter),
                "fused_full": fused_full,
                "fused_selected": fused_selected,
                "timing": {"duration_ms": duration_ms},
            }
        )

    def _rerank(
        self, question, candidates, top_k, *, attempt, initial, observe=False
    ) -> RerankTrace:
        captured: list[RerankObservation] = []

        def observer(**kwargs):
            captured.append(RerankObservation(**kwargs))

        if observe and _accepts(self._reranker.rerank, "observer"):
            hits = self._reranker.rerank(
                question, candidates, top_k, observer=observer
            )
        else:
            hits = self._reranker.rerank(question, candidates, top_k)
        self._last_reranked = hits
        observation = captured[0] if captured else None
        if observation is None:
            return RerankTrace(enabled=True)
        scores = [
            {
                "chunk_id": pair[0].chunk_id,
                "score": float(pair[1]),
                "rank": rank,
            }
            for rank, pair in enumerate(observation.scores, start=1)
        ]
        sorted_full = [
            {
                "chunk_id": pair[0].chunk_id,
                "score": float(pair[1]),
                "rank": rank,
            }
            for rank, pair in enumerate(observation.sorted_full, start=1)
        ]
        return RerankTrace(
            enabled=True,
            device=observation.device,
            dtype=observation.dtype,
            input=_candidate_trace(observation.input_hits),
            scores=scores,
            sorted_full=sorted_full,
            selected=_candidate_trace(hits),
        )

def pipeline_matcher(
    config: EffectiveConfig, retrieval: RetrievalConfig
) -> TitleMatcher | None:
    """Load the title matcher only when sufficiency is part of the variant."""
    if not (config.sufficiency and config.sufficiency.get("enabled")):
        return None
    return TitleMatcher.from_snapshot(retrieval.index_config().snapshot_dir)


def _accepts(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _candidate_trace(hits: Sequence[Hit]) -> list[CandidateTrace]:
    return [
        CandidateTrace(
            chunk_id=hit.chunk_id,
            score=float(hit.score),
            rank=index + 1,
        )
        for index, hit in enumerate(hits)
    ]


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
            use_adapter=bool(config.adapter),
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
            remote = self._ladder.verifier.remote
            completion_model = base_model
            if remote is not None:
                from pokerag.llm.remote_verifier import ConsoleVerifierCompletion

                completion_model = ConsoleVerifierCompletion(remote, self._root)
            verifier = QwenVerifier(
                completion_model,
                (self._root / self._ladder.verifier.system_prompt).read_text(encoding="utf-8"),
                (self._root / self._ladder.verifier.user_prompt).read_text(encoding="utf-8"),
                max_new_tokens=remote.max_new_tokens if remote is not None else 256,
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
        import uuid

        return ExecutionTrace(
            trace_id=uuid.uuid4().hex,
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
        recorder: TraceRecorder | None = None,
    ) -> tuple[RetrievalResult, ExecutionTrace]:
        trace = recorder.trace if recorder is not None else trace
        trace = trace or self.new_trace(config, query_id=query_id)
        started = time.perf_counter()
        retrieval_event = None
        if recorder is not None:
            retrieval_event = recorder.begin("retrieval")
        try:
            if retrieval_event is not None:
                with parent_scope(retrieval_event):
                    result = self.retrieval.retrieve(
                        question, config, filters, query_id=query_id, recorder=recorder
                    )
            else:
                result = self.retrieval.retrieve(
                    question, config, filters, query_id=query_id, recorder=recorder
                )
        except Exception as error:
            trace.status = "error"
            trace.error = str(error)
            trace.stages.append(StageEvent(name="retrieval", status="error", detail=str(error)))
            if recorder is not None:
                if retrieval_event is not None:
                    recorder.end(retrieval_event, status="error", detail=str(error))
                else:
                    recorder.event("retrieval", status="error", detail=str(error))
            raise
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
        if recorder is not None and retrieval_event is not None:
            recorder.end(
                retrieval_event,
                status="skipped" if mode == "off" else "completed",
            )
            recorder.add_active(retrieval_ms=float(result.trace.timing.duration_ms or 0.0))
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
        recorder: TraceRecorder | None = None,
    ) -> tuple[Answer, ExecutionTrace]:
        trace = recorder.trace if recorder is not None else trace
        trace = trace or self.new_trace(config, query_id=query_id)
        if trace.retrieval is None:
            trace.retrieval = result.trace
        started = time.perf_counter()
        generation_event = None
        if recorder is not None:
            generation_event = recorder.begin("generation")
        try:
            if recorder is not None:
                with trace_scope(recorder), parent_scope(generation_event):
                    answer = generator.generate(question, result.hits)
            else:
                answer = generator.generate(question, result.hits)
        except Exception as error:
            trace.status = "error"
            trace.error = str(error)
            trace.stages.append(StageEvent(name="generation", status="error", detail=str(error)))
            if recorder is not None:
                if generation_event is not None:
                    recorder.end(generation_event, status="error", detail=str(error))
                else:
                    recorder.event("generation", status="error", detail=str(error))
            raise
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
            if recorder is None or not trace.tool_calls:
                trace.tool_calls = [
                    ToolCallEvent(
                        tool=str(item.get("tool")),
                        arguments=dict(item.get("arguments") or {}),
                        trigger=item.get("trigger"),
                        authorized=item.get("authorized"),
                        ok=item.get("ok"),
                        elapsed_ms=item.get("elapsed_ms"),
                        error=item.get("error"),
                        data=item.get("data"),
                        message=item.get("message"),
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

        retrieved = CitationBuilder.retrieved(result.hits)
        model_citations = CitationBuilder.model_citations(answer, result.hits)
        trace.citations = list(model_citations)
        trace.citations_detail = CitationsDetail(
            retrieved=list(retrieved),
            model=list(model_citations),
            display_fallback=[],
        )
        trace.stages.append(StageEvent(name="citations", status="completed"))
        trace.status = "abstained" if answer.abstained else "ok"
        if recorder is not None:
            if generation_event is not None:
                recorder.end(generation_event)
            recorder.add_active(generation_ms=duration)
            recorder.sample_resources("after_generation", scope="process")
            recorder.finish(
                answer=answer,
                retrieved=retrieved,
                model_citations=model_citations,
                status=trace.status,
            )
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
        recorder: TraceRecorder | None = None,
    ) -> ExecutionResult:
        result, trace = self.retrieve_stage(
            question,
            config,
            filters=filters,
            trace=trace,
            query_id=query_id,
            recorder=recorder,
        )
        answer, trace = self.generate_stage(
            question,
            result,
            generator,
            config,
            trace=trace,
            query_id=query_id,
            recorder=recorder,
        )
        return ExecutionResult(answer=answer, hits=result.hits, retrieval=result, trace=trace)
