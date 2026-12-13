"""Run one ladder variant over a query set and record predictions + manifest.

The runner is the only place that combines retrieval, generation, evaluation
output and the run manifest. It accepts injected components so the wiring can be
tested without a GPU.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pokerag.bench.manifest import (
    ModelSpec,
    RequestRecord,
    SamplingSpec,
    build_manifest,
    write_run,
)
from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import write_jsonl
from pokerag.eval.qrels import load_queries
from pokerag.llm.agent import AgenticGenerator
from pokerag.llm.base import Answer, Generator
from pokerag.llm.config import Ladder, load_ladder
from pokerag.llm.planner import plan_subqueries
from pokerag.llm.prompts import PromptSet, load_prompt_set
from pokerag.llm.qwen import QwenGenerator
from pokerag.llm.sufficiency import TitleMatcher, evidence_sufficiency
from pokerag.llm.temporal import check_temporal
from pokerag.llm.verify import QwenVerifier, VerifyingGenerator
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.pipeline import Retriever
from pokerag.retrieval.rerank import CrossEncoderReranker
from pokerag.retrieval.rerank import Reranker as RerankerLike
from pokerag.retrieval.types import Hit
from pokerag.tools.catalog import load_document_catalog
from pokerag.tools.registry import build_registry

DEFAULT_RETRIEVAL = "configs/retrieval.v2.yaml"


class RetrieverLike(Protocol):
    index_version: str
    strategy: str

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5) -> list[Hit]: ...

    def close(self) -> None: ...


class FakeGenerator(Protocol):
    name: str

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer: ...


def _citation_payload(answer: Answer, hits: Sequence[Hit]) -> list[dict]:
    by_id = {hit.chunk_id: hit for hit in hits}
    citations: list[dict] = []
    for chunk_id in answer.cited_chunk_ids:
        hit = by_id.get(chunk_id)
        if hit is None:
            continue
        citations.append(
            {
                "chunkId": hit.chunk_id,
                "docId": hit.doc_id,
                "charStart": hit.char_start,
                "charEnd": hit.char_end,
            }
        )
    return citations


def _free_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


def prompt_set_for(ladder: Ladder, variant_name: str, root: Path) -> PromptSet:
    variant = ladder.configs[variant_name]
    return load_prompt_set(
        root / variant.system_prompt,
        root / variant.user_prompt,
        root / variant.fewshot if variant.fewshot else None,
    )


def run_variant(
    *,
    ladder_path: str | Path,
    variant_name: str,
    queries_path: str | Path,
    run_index: int = 0,
    limit: int | None = None,
    device: str | None = None,
    out_root: str | Path = "artifacts/runs",
    retrieval_config: str | Path = DEFAULT_RETRIEVAL,
    mode: str | None = None,
    rerank: bool | None = None,
    planner: bool | None = None,
    verifier: bool | None = None,
    sufficiency: bool | None = None,
    retry: bool | None = None,
    sufficiency_threshold: float = 0.6,
    load_in_4bit: bool = False,
    reranker_device: str | None = None,
    generator: Generator | None = None,
    retriever: RetrieverLike | None = None,
    reranker: RerankerLike | None = None,
) -> Path:
    ladder_path = Path(ladder_path)
    ladder = load_ladder(ladder_path)
    ladder.require_pinned()
    if variant_name not in ladder.configs:
        raise ValueError(f"variant tidak dikenal: {variant_name}")
    if run_index >= len(ladder.sampling.seeds):
        raise ValueError(
            f"run_index {run_index} melebihi daftar seed {ladder.sampling.seeds}"
        )

    variant = ladder.configs[variant_name]
    root = ladder_path.resolve().parent.parent
    prompts = prompt_set_for(ladder, variant_name, root)
    queries = load_queries(Path(queries_path))
    ordered = [queries[key] for key in sorted(queries)]
    if limit is not None:
        ordered = ordered[:limit]

    cfg = load_retrieval_config(Path(retrieval_config))
    effective_mode = mode or variant.retrieval.mode
    if effective_mode not in ("off", "dense", "bm25", "hybrid"):
        raise ValueError(f"mode tidak dikenal: {effective_mode}")
    uses_retrieval = effective_mode != "off"
    use_planner = variant.planner if planner is None else planner
    use_verifier = variant.verifier if verifier is None else verifier
    use_sufficiency = variant.sufficiency if sufficiency is None else sufficiency
    use_retry = use_sufficiency if retry is None else retry
    sufficiency_cfg = ladder.sufficiency if use_sufficiency else None
    use_rerank = (variant.reranker if rerank is None else rerank) and uses_retrieval
    if use_rerank and ladder.reranker is None:
        raise ValueError("config memakai reranker tetapi blok reranker tidak ada")
    candidate_k = (
        ladder.reranker.candidates
        if use_rerank and ladder.reranker is not None
        else variant.retrieval.top_k
    )

    owns_retriever = False
    if uses_retrieval and retriever is None:
        retriever = Retriever(cfg, strategy=variant.retrieval.strategy)
        owns_retriever = True
    if use_rerank and reranker is None and ladder.reranker is not None:
        reranker = CrossEncoderReranker(ladder.reranker, device=reranker_device)

    seed = ladder.sampling.seeds[run_index]

    # Two passes on purpose. bge-m3 and a 1.5B generator do not fit together in
    # 6 GB: retrieval first, free the embedder, then load the generator. The
    # per-query latency still includes both parts.
    hits_by_query: dict[str, list[Hit]] = {query.query_id: [] for query in ordered}
    retrieval_ms: dict[str, float] = {query.query_id: 0.0 for query in ordered}
    sufficiency_scores: dict[str, float] = {}
    sufficiency_titles: dict[str, tuple[str, ...]] = {}
    retried_queries: set[str] = set()
    retrieval_trace_by_query: dict[str, dict | None] = {
        query.query_id: None for query in ordered
    }
    index_version = "off"

    matcher = (
        TitleMatcher.from_snapshot(cfg.index_config().snapshot_dir)
        if use_sufficiency
        else None
    )

    if uses_retrieval and retriever is not None:
        index_version = retriever.index_version
        # Warm the embedder before timing; loading bge-m3 takes ~30 s on this
        # machine and must not be charged to the first user query.
        retriever.search("warmup", mode=effective_mode, top_k=1)
        try:
            for query in ordered:
                started = time.perf_counter()
                subqueries = (
                    plan_subqueries(query.text) if use_planner else [query.text]
                )
                search_kwargs = (
                    {"filters": query.filters} if query.filters is not None else {}
                )
                candidates: list[Hit] = []
                seen: set[str] = set()
                for subquery in subqueries:
                    for hit in retriever.search(
                        subquery,
                        mode=effective_mode,
                        top_k=candidate_k,
                        **search_kwargs,
                    ):
                        if hit.chunk_id not in seen:
                            seen.add(hit.chunk_id)
                            candidates.append(hit)
                hits = (
                    reranker.rerank(query.text, candidates, variant.retrieval.top_k)
                    if use_rerank and reranker is not None
                    else candidates[: variant.retrieval.top_k]
                )
                if use_sufficiency and sufficiency_cfg is not None:
                    score, titles = evidence_sufficiency(
                        hits, matcher, question=query.text
                    )
                    attempts = [
                        {
                            "attempt": 1,
                            "score": score,
                            "threshold": sufficiency_threshold,
                            "sufficient": score >= sufficiency_threshold,
                        }
                    ]
                    retried = False
                    if (
                        score < sufficiency_threshold
                        and use_retry
                        and use_rerank
                        and reranker is not None
                    ):
                        seen_ids = {hit.chunk_id for hit in candidates}
                        wider: list[Hit] = []
                        for subquery in subqueries:
                            for hit in retriever.search(
                                subquery,
                                mode=effective_mode,
                                top_k=int(candidate_k * sufficiency_cfg.retry_factor),
                                **search_kwargs,
                            ):
                                if hit.chunk_id not in seen_ids:
                                    seen_ids.add(hit.chunk_id)
                                    wider.append(hit)
                        retried = True
                        retried_queries.add(query.query_id)
                        if wider:
                            hits = reranker.rerank(
                                query.text,
                                candidates + wider,
                                variant.retrieval.top_k,
                            )
                            score, titles = evidence_sufficiency(
                                hits, matcher, question=query.text
                            )
                            attempts.append(
                                {
                                    "attempt": 2,
                                    "score": score,
                                    "threshold": sufficiency_threshold,
                                    "sufficient": score >= sufficiency_threshold,
                                }
                            )
                    sufficiency_scores[query.query_id] = score
                    sufficiency_titles[query.query_id] = titles
                    retrieval_trace_by_query[query.query_id] = {
                        "attempts": 2 if retried else len(attempts),
                        "retry_triggered": retried,
                        "sufficiency": attempts,
                    }
                hits_by_query[query.query_id] = hits
                retrieval_ms[query.query_id] = (time.perf_counter() - started) * 1000
        finally:
            if owns_retriever:
                retriever.close()
                retriever = None
            if use_rerank:
                reranker = None
            gc.collect()
            _free_cuda()

    adapter_path: str | None = None
    if variant.adapter.enabled and variant.adapter.path:
        candidate = (root / variant.adapter.path.format(seed=seed)).resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"adapter tidak ditemukan: {candidate}")
        adapter_path = str(candidate)

    tool_registry = None
    if generator is None:
        base = QwenGenerator(
            ladder.base_model,
            ladder.sampling,
            prompts,
            seed=seed,
            use_evidence=uses_retrieval,
            device=device,
            load_in_4bit=load_in_4bit,
            adapter_path=adapter_path,
        )
        answerer = base
        if variant.tools:
            catalog = load_document_catalog(cfg.index_config())
            tool_registry = build_registry(
                catalog,
                variant.tools,
                max_output_chars=ladder.tool_policy.max_output_chars,
                timeout_seconds=ladder.tool_policy.timeout_seconds,
            )
            answerer = AgenticGenerator(
                base,
                tool_registry,
                max_calls=ladder.tool_policy.max_calls,
                temporal_checker=check_temporal,
            )
        if use_verifier:
            if ladder.verifier is None:
                raise ValueError("config memakai verifier tetapi blok verifier tidak ada")
            verifier_system = (root / ladder.verifier.system_prompt).read_text(
                encoding="utf-8"
            )
            verifier_user = (root / ladder.verifier.user_prompt).read_text(
                encoding="utf-8"
            )
            repair_user = (root / ladder.verifier.repair_user_prompt).read_text(
                encoding="utf-8"
            )
            generator = VerifyingGenerator(
                answerer,
                QwenVerifier(base, verifier_system, verifier_user),
                system_prompt=base.system_text,
                repair_template=repair_user,
                max_repairs=ladder.verifier.max_repairs,
                temporal_checker=check_temporal if variant.tools else None,
            )
        else:
            generator = answerer

    predictions: list[dict] = []
    records: list[RequestRecord] = []
    for query in ordered:
        hits = hits_by_query[query.query_id]
        retrieval_trace = retrieval_trace_by_query[query.query_id]
        started = time.perf_counter()
        last_attempt = (
            (retrieval_trace or {}).get("sufficiency", [{}])[-1]
            if retrieval_trace
            else {}
        )
        if use_sufficiency and not last_attempt.get("sufficient", True):
            answer = Answer(text="Not enough evidence in the corpus.", abstained=True)
        else:
            answer = generator.generate(query.text, hits)
        generation_ms = (time.perf_counter() - started) * 1000

        predictions.append(
            {
                "query_id": query.query_id,
                "text": answer.text,
                "abstained": answer.abstained,
                "citations": _citation_payload(answer, hits),
                "verified": answer.verified,
                "repairs": answer.repairs,
                "sufficiency": sufficiency_scores.get(query.query_id),
                "sufficiency_titles": list(sufficiency_titles.get(query.query_id, ())),
                "retried": query.query_id in retried_queries,
                "tool_trace": list(answer.tool_trace),
                "tool_citations": list(answer.tool_citations),
                "authorization_summary": answer.authorization_summary,
                "temporal": answer.temporal,
                "verification": answer.verification,
                "retrieval": retrieval_trace_by_query.get(query.query_id),
            }
        )
        records.append(
            RequestRecord(
                query_id=query.query_id,
                latency_ms=retrieval_ms[query.query_id] + generation_ms,
                input_tokens=answer.prompt_tokens,
                output_tokens=answer.completion_tokens,
                abstained=answer.abstained,
                cited_chunk_ids=answer.cited_chunk_ids,
            )
        )
    manifest = build_manifest(
        run_set=variant_name,
        run_index=run_index,
        snapshot=cfg.index_config().snapshot,
        index_version=index_version,
        strategy=variant.retrieval.strategy,
        mode=effective_mode,
        config_path=ladder_path,
        prompt_path=root / variant.system_prompt,
        queries_path=Path(queries_path),
        model=ModelSpec(
            model_id=ladder.base_model.model_id,
            revision=ladder.base_model.revision,
            dtype=ladder.base_model.dtype,
            device=ladder.base_model.device,
        ),
        sampling=SamplingSpec(
            temperature=ladder.sampling.temperature,
            top_p=ladder.sampling.top_p,
            max_new_tokens=ladder.sampling.max_new_tokens,
            seed=seed,
        ),
        extra={
            "variant": variant_name,
            "prompt_set_version": prompts.version,
            "prompt_user": variant.user_prompt,
            "prompt_fewshot": variant.fewshot,
            "retrieval_candidates": candidate_k,
            "rerank": use_rerank,
            "reranker_model": ladder.reranker.model_id if ladder.reranker else None,
            "reranker_revision": ladder.reranker.revision if ladder.reranker else None,
            "mode_override": mode,
            "load_in_4bit": load_in_4bit,
            "reranker_device": reranker_device,
            "filters": {
                query.query_id: query.filters.as_dict()
                for query in ordered
                if query.filters is not None
            }
            or None,
            "tools": list(variant.tools),
            "tool_policy": ladder.tool_policy.model_dump(),
            "tool_schema_sha256": (
                tool_registry.schema_sha256() if tool_registry is not None else None
            ),
            "temporal_policy": {
                "enabled": bool(variant.tools),
                "checker": "deterministic_v1",
            },
            "tool_trace_version": "v1",
            "sufficiency": use_sufficiency,
            "retrieval_retry": use_retry,
            "sufficiency_threshold": sufficiency_threshold,
            "planner": use_planner,
            "verifier": use_verifier,
            "verifier_max_repairs": (
                ladder.verifier.max_repairs if ladder.verifier else 0
            ),
            "sufficiency_retry_factor": (
                sufficiency_cfg.retry_factor if sufficiency_cfg else None
            ),
            "sufficiency_retried": len(retried_queries),
            "adapter": variant.adapter.path,
            "adapter_path": adapter_path,
            "adapter_sha256": (
                sha256_file(Path(adapter_path) / "adapter_model.safetensors")
                if adapter_path
                and (Path(adapter_path) / "adapter_model.safetensors").exists()
                else None
            ),
        },
    )
    run_dir = write_run(out_root, manifest, records)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    return run_dir
