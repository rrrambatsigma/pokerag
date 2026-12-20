"""Run one ladder variant over a query set and record predictions + manifest.

The runner owns the offline resource lifecycle: retrieval and reranking run
first, then the embedder and reranker are released before the generator loads.
The orchestration itself is shared with the API through
``pokerag.llm.execution``.
"""

from __future__ import annotations

from tqdm.auto import tqdm

import gc
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pokerag.bench.manifest import (
    new_run_id,
    ModelSpec,
    RequestRecord,
    SamplingSpec,
    build_manifest,
    write_run,
)
from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import write_jsonl
from pokerag.eval.qrels import load_queries
from pokerag.llm.base import Answer, Generator
from pokerag.llm.config import load_ladder
from pokerag.llm.execution import (
    CitationBuilder,
    ExecutionPipeline,
    GeneratorFactory,
    RetrievalPipeline,
    RetrievalResult,
    build_effective_config,
    pipeline_matcher,
)
from pokerag.llm.trace import ExecutionTrace
from pokerag.llm.trace_recorder import TraceRecorder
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


def _free_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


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
    sufficiency_threshold: float | None = None,
    load_in_4bit: bool = False,
    reranker_device: str | None = None,
    generator: Generator | None = None,
    retriever: RetrieverLike | None = None,
    reranker: RerankerLike | None = None,
    trace_sink: dict[str, ExecutionTrace] | None = None,
    trace_enabled: bool = False,
    strategy: str | None = None,
    top_k: int | None = None,
    candidate_k: int | None = None,
    tools: bool | None = None,
    research_protocol: str = "not_assessed",
    no_overwrite: bool = False,
    progress: bool = False,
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
    if ladder.verifier is not None and ladder.verifier.remote is not None and (variant.verifier if verifier is None else verifier):
        from pokerag.llm.remote_verifier import api_key, require_opt_in

        require_opt_in()
        api_key(root)
    factory = GeneratorFactory(ladder, root)
    prompts = factory.prompt_set(variant_name)
    queries = load_queries(Path(queries_path))
    ordered = [queries[key] for key in sorted(queries)]
    if limit is not None:
        ordered = ordered[:limit]

    cfg = load_retrieval_config(Path(retrieval_config))
    overrides = {
        "mode": mode,
        "rerank": rerank,
        "planner": planner,
        "verifier": verifier,
        "sufficiency": sufficiency,
        "retry": retry,
        "sufficiency_threshold": sufficiency_threshold,
        "strategy": strategy,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "tools": tools,
    }
    seed = ladder.sampling.seeds[run_index]
    chosen_strategy = strategy or variant.retrieval.strategy
    effective_mode = mode or variant.retrieval.mode
    use_rerank = (variant.reranker if rerank is None else rerank) and effective_mode != "off"
    owns_retriever = False
    if effective_mode != "off" and retriever is None:
        retriever = Retriever(cfg, strategy=chosen_strategy)
        owns_retriever = True
    if use_rerank and reranker is None and ladder.reranker is not None:
        reranker = CrossEncoderReranker(ladder.reranker, device=reranker_device)

    config = build_effective_config(
        ladder=ladder,
        variant_name=variant_name,
        retrieval=cfg,
        root=root,
        prompts=prompts,
        seed=seed,
        device=device,
        load_in_4bit=load_in_4bit,
        overrides=overrides,
        index_version=getattr(retriever, "index_version", None),
        reranker_device=reranker_device,
        retrieval_config_path=str(retrieval_config),
        research_protocol=research_protocol,
    )

    matcher = pipeline_matcher(config, cfg)
    retrieval_pipeline = RetrievalPipeline(
        lambda _strategy: retriever, reranker, matcher
    )
    execution = ExecutionPipeline(retrieval_pipeline, factory)

    results: dict[str, RetrievalResult] = {}
    traces: dict[str, ExecutionTrace] = {}
    recorders: dict[str, TraceRecorder] = {}
    retrieval_ms: dict[str, float] = {}
    timing = {"warmup_ms": 0.0, "retrieval_pass_ms": 0.0, "inter_pass_ms": 0.0,
              "generation_pass_ms": 0.0, "model_load_ms": 0.0}
    run_id = new_run_id(variant_name, run_index)
    run_dir = Path(out_root) / run_id
    if no_overwrite and run_dir.exists():
        raise FileExistsError(f"run sudah ada dan no_overwrite aktif: {run_dir}")
    if trace_enabled:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    try:
        if retriever is not None and config.retrieval["mode"] != "off":
            warm = time.perf_counter()
            retriever.search("warmup", mode=str(config.retrieval["mode"]), top_k=1)
            timing["warmup_ms"] = round((time.perf_counter() - warm) * 1000, 3)
        for query in tqdm(ordered, desc=f"{variant_name} retrieval", unit="query", disable=not progress, position=1, leave=False):
            started = time.perf_counter()
            filters = query.filters if config.retrieval["filter_allowed"] else None
            recorder = (
                TraceRecorder(
                    variant=config.variant,
                    canonical=config.canonical,
                    effective_config=config.model_dump(),
                    run_id=run_id,
                    query_id=query.query_id,
                )
                if trace_enabled
                else None
            )
            result, trace_value = execution.retrieve_stage(
                query.text,
                config,
                filters=filters,
                query_id=query.query_id,
                recorder=recorder,
            )
            results[query.query_id] = result
            traces[query.query_id] = trace_value
            if recorder is not None:
                recorders[query.query_id] = recorder
            retrieval_ms[query.query_id] = (time.perf_counter() - started) * 1000
    finally:
        if owns_retriever and retriever is not None:
            retriever.close()
        if reranker is not None:
            reranker = None
        execution.release_retrieval()
        retriever = None
        reranker = None
        gc.collect()
        _free_cuda()
        if trace_enabled:
            for recorder in recorders.values():
                recorder.sample_resources("after_retrieval_release")

    timing["retrieval_pass_ms"] = round(sum(retrieval_ms.values()), 3)
    retrieval_finished = time.perf_counter()
    timing["inter_pass_ms"] = 0.0
    tool_registry = None
    if generator is None:
        timing["inter_pass_ms"] = round(
            (time.perf_counter() - retrieval_finished) * 1000, 3
        )
        load_started = time.perf_counter()
        base, _adapter_path = factory.build_base(config, prompts)
        timing["model_load_ms"] = round((time.perf_counter() - load_started) * 1000, 3)
        if config.tools:
            catalog = load_document_catalog(cfg.index_config())
            tool_registry = build_registry(
                catalog,
                config.tools,
                max_output_chars=ladder.tool_policy.max_output_chars,
                timeout_seconds=ladder.tool_policy.timeout_seconds,
            )
        generator = factory.wrap(
            base, config, prompts, tool_registry=tool_registry
        )

    generation_started = time.perf_counter()
    predictions: list[dict] = []
    evidence_rows: list[dict] = []
    records: list[RequestRecord] = []
    for query in tqdm(ordered, desc=f"{variant_name} generation", unit="query", disable=not progress, position=1, leave=False):
        result = results[query.query_id]
        trace = traces[query.query_id]
        started = time.perf_counter()
        recorder = recorders.get(query.query_id)
        answer, trace = execution.generate_stage(
            query.text,
            result,
            generator,
            config,
            trace=trace,
            query_id=query.query_id,
            recorder=recorder,
        )
        generation_ms = (time.perf_counter() - started) * 1000
        if trace_sink is not None:
            trace_sink[query.query_id] = trace

        hits = list(result.hits)
        evidence_rows.append(
            {
                "query_id": query.query_id,
                "retrieval_status": "skipped" if str(config.retrieval["mode"]) == "off" else "retrieved",
                "mode": str(config.retrieval["mode"]),
                "strategy": str(config.retrieval["strategy"]),
                "snapshot": config.corpus.get("snapshot"),
                "index_version": config.corpus.get("index_version"),
                "final_evidence": [
                    {
                        "chunk_id": hit.chunk_id,
                        "doc_id": hit.doc_id,
                        "char_start": hit.char_start,
                        "char_end": hit.char_end,
                        "score": float(hit.score),
                        "rank": hit.rank,
                    }
                    for hit in hits
                ],
                "context_chars": sum(len(hit.text) for hit in hits) if hits else 0,
                "model_input_tokens": answer.prompt_tokens,
                "evidence_tokens": None,
            }
        )

        predictions.append(
            {
                "query_id": query.query_id,
                "text": answer.text,
                "abstained": answer.abstained,
                "citations": CitationBuilder.manifest_projection(answer, result.hits),
                "verified": answer.verified,
                "repairs": answer.repairs,
                "sufficiency": result.sufficiency,
                "sufficiency_titles": list(result.titles),
                "retried": result.retried,
                "tool_trace": list(answer.tool_trace),
                "tool_citations": list(answer.tool_citations),
                "authorization_summary": answer.authorization_summary,
                "temporal": answer.temporal,
                "verification": answer.verification,
                "retrieval": (
                    {
                        "attempts": (
                            len(result.attempts)
                            if result.attempts
                            else (2 if result.retried else 1)
                        ),
                        "retry_triggered": result.retried,
                        "sufficiency": [item.model_dump() for item in result.attempts],
                        "titles": list(result.titles),
                    }
                    if config.sufficiency and config.sufficiency.get("enabled")
                    else None
                ),
            }
        )
        records.append(
            RequestRecord(
                query_id=query.query_id,
                latency_ms=retrieval_ms[query.query_id] + generation_ms,
                input_tokens=answer.prompt_tokens,
                output_tokens=answer.completion_tokens,
                abstained=answer.abstained,
                repairs=answer.repairs,
                cited_chunk_ids=answer.cited_chunk_ids,
            )
        )

    timing["generation_pass_ms"] = round((time.perf_counter() - generation_started) * 1000, 3)
    evidence_path = Path(out_root) / run_id / "evidence.jsonl"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in evidence_rows
    )
    evidence_path.write_text(evidence_text, encoding="utf-8")
    evidence_info = {
        "path": "evidence.jsonl",
        "count": len(evidence_rows),
        "bytes": len(evidence_text.encode("utf-8")),
        "sha256": hashlib.sha256(evidence_text.encode("utf-8")).hexdigest(),
    }
    trace_info = None
    if trace_enabled and recorders:
        trace_path = Path(out_root) / run_id / "traces.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(
            recorders[query.query_id].trace.model_dump_json()
            for query in ordered
            if query.query_id in recorders
        )
        trace_path.write_text(body + "\n", encoding="utf-8")
        raw = trace_path.read_bytes()
        trace_info = {
            "enabled": True,
            "schema": "v2",
            "path": "traces.jsonl",
            "count": sum(1 for query in ordered if query.query_id in recorders),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    elif trace_enabled:
        trace_info = {"enabled": True, "schema": "v2", "count": 0}

    adapter_path = factory.adapter_path(variant_name, seed)
    manifest = build_manifest(
        run_set=variant_name,
        run_index=run_index,
        snapshot=cfg.index_config().snapshot,
        index_version=config.corpus.get("index_version") or "off",
        strategy=chosen_strategy,
        mode=str(config.retrieval["mode"]),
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
            "canonical": config.canonical,
            "effective": config.model_dump(),
            "prompt_set_version": prompts.version,
            "prompt_user": variant.user_prompt,
            "prompt_fewshot": variant.fewshot,
            "retrieval_candidates": config.retrieval["candidate_k"],
            "rerank": bool(config.reranker),
            "reranker_model": ladder.reranker.model_id if config.reranker else None,
            "reranker_revision": ladder.reranker.revision if config.reranker else None,
            "mode_override": mode,
            "dense_search": config.retrieval["dense_search"],
            "load_in_4bit": load_in_4bit,
            "reranker_device": reranker_device,
            "filters": {
                query.query_id: query.filters.as_dict()
                for query in ordered
                if config.retrieval["filter_allowed"] and query.filters is not None
            }
            or None,
            "tools": list(config.tools),
            "tool_policy": ladder.tool_policy.model_dump(),
            "tool_schema_sha256": (
                tool_registry.schema_sha256() if tool_registry is not None else None
            ),
            "temporal_policy": {
                "enabled": bool(variant.tools),
                "checker": "deterministic_v1",
            },
            "tool_trace_version": "v1",
            "sufficiency": bool(config.sufficiency and config.sufficiency.get("enabled")),
            "retrieval_retry": bool(config.sufficiency and config.sufficiency.get("retry")),
            "sufficiency_threshold": (
                config.sufficiency.get("threshold") if config.sufficiency else None
            ),
            "planner": config.planner,
            "research_protocol": config.research_protocol,
            "verifier": bool(config.verifier and config.verifier.get("enabled")),
            "verifier_max_repairs": (
                ladder.verifier.max_repairs if config.verifier else 0
            ),
            "sufficiency_retry_factor": (
                config.sufficiency.get("retry_factor") if config.sufficiency else None
            ),
            "sufficiency_retried": sum(1 for item in results.values() if item.retried),
            "trace": trace_info,
            "evidence": evidence_info,
            "timing": timing,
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
