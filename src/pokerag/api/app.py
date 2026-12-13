"""FastAPI application for the PokeRAG chat UI.

The app is a thin layer over the existing retrieval pipeline and a generator
interface. Until the Qwen backend exists, ``StubGenerator`` keeps the contract
real so the UI can be wired without a GPU.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException, Query

from pokerag.api.models import (
    MODES,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Citation,
    FilterModel,
    HealthResponse,
    SearchResponse,
)
from pokerag.llm.base import Generator
from pokerag.llm.config import Ladder, load_ladder
from pokerag.llm.execution import (
    CitationBuilder,
    EffectiveConfig,
    ExecutionPipeline,
    GeneratorFactory,
    RetrievalPipeline,
    build_effective_config,
)
from pokerag.llm.stub import StubGenerator
from pokerag.llm.sufficiency import TitleMatcher
from pokerag.llm.trace_recorder import TraceRecorder
from pokerag.llm.trace import CitationsDetail
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.document_meta import DocMeta, load_doc_meta
from pokerag.retrieval.filters import MetadataFilter
from pokerag.retrieval.pipeline import Retriever
from pokerag.retrieval.rerank import Reranker
from pokerag.retrieval.types import Hit

DEFAULT_CONFIG = "configs/retrieval.v2.yaml"
FILTER_BLOCKED_VARIANTS = {"B0", "B1", "B2"}


class RetrieverLike(Protocol):
    strategy: str
    collection: str
    index_version: str

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[Hit]: ...

    def close(self) -> None: ...


class RetrieverPool:
    """One retriever per strategy, built on first use and closed on shutdown."""

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._cache: dict[str, RetrieverLike] = {}

    def get(self, strategy: str) -> RetrieverLike:
        if strategy not in self._cache:
            self._cache[strategy] = Retriever(self._cfg, strategy=strategy)
        return self._cache[strategy]

    def close(self) -> None:
        for retriever in self._cache.values():
            retriever.close()
        self._cache.clear()


class MappingPool:
    """Test double: a fixed mapping of strategy to retriever."""

    def __init__(self, retrievers: Mapping[str, RetrieverLike]) -> None:
        self._retrievers = dict(retrievers)

    def get(self, strategy: str) -> RetrieverLike:
        retriever = self._retrievers.get(strategy)
        if retriever is None:
            raise HTTPException(
                status_code=400,
                detail=f"strategy '{strategy}' tidak tersedia; pilihan: {sorted(self._retrievers)}",
            )
        return retriever

    def close(self) -> None:
        for retriever in self._retrievers.values():
            retriever.close()


def _citation(n: int, hit: Hit, meta: Mapping[str, DocMeta]) -> Citation:
    document = meta.get(hit.doc_id)
    return Citation(
        n=n,
        chunkId=hit.chunk_id,
        docId=hit.doc_id,
        title=document.title if document else hit.doc_id,
        dex=document.dex if document else None,
        types=list(document.types) if document else [],
        headingPath=list(hit.heading_path),
        excerpt=" ".join(hit.text.split())[:280],
        url=hit.url or (document.url if document else ""),
        score=round(float(hit.score), 6),
    )


def _citations_from_refs(refs, hits, meta) -> list[Citation]:
    by_id = {hit.chunk_id: hit for hit in hits}
    citations: list[Citation] = []
    for ref in refs:
        hit = by_id.get(ref.chunk_id)
        if hit is not None:
            citations.append(_citation(len(citations) + 1, hit, meta))
    return citations


def _check_mode(mode: str) -> str:
    if mode not in MODES:
        raise HTTPException(status_code=400, detail=f"mode tidak dikenal: {mode}")
    return mode


def _filter_from_model(model: FilterModel | None) -> MetadataFilter | None:
    """Translate the HTTP filter shape into the retrieval type."""
    if model is None:
        return None
    try:
        filters = MetadataFilter(
            types=tuple(model.types),
            type_mode=model.typeMode,
            generations=(model.generation,) if model.generation else (),
            doc_ids=tuple(model.docIds),
            heading_contains=model.heading,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return None if filters.is_empty else filters


def _filter_from_query(
    types: Sequence[str] | None,
    generations: Sequence[int] | None,
    doc_ids: Sequence[str] | None,
    heading: str | None,
) -> MetadataFilter | None:
    try:
        filters = MetadataFilter(
            types=tuple(types or ()),
            generations=tuple(generations or ()),
            doc_ids=tuple(doc_ids or ()),
            heading_contains=heading,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return None if filters.is_empty else filters


def _search_kwargs(filters: MetadataFilter | None) -> dict:
    """Do not pass an empty filter, so fake/test retrievers keep their old shape."""
    return {"filters": filters} if filters is not None else {}


def create_app(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    retrievers: Mapping[str, RetrieverLike] | None = None,
    doc_meta: Mapping[str, DocMeta] | None = None,
    generator: Generator | None = None,
    reranker: Reranker | None = None,
    planner: bool = False,
    variant_name: str | None = None,
    variant_engine=None,
    ladder: Ladder | None = None,
    ladder_path: str | Path = "configs/ladder.yaml",
    device: str | None = None,
    reranker_device: str | None = None,
    load_in_4bit: bool = False,
    tools: Sequence[str] = (),
    temporal: bool = False,
    filter_enabled: bool = True,
    retrieval_enabled: bool = True,
    sufficiency: bool = False,
    retrieval_retry: bool = False,
    sufficiency_threshold: float = 0.6,
    sufficiency_retry_factor: int = 2,
) -> FastAPI:
    cfg = load_retrieval_config(Path(config_path))
    ladder = ladder or load_ladder(Path(ladder_path))
    root = Path(ladder_path).resolve().parent.parent
    pinned_variant = variant_name if variant_name in ladder.configs else "B4"
    variant_engine = variant_engine
    factory = GeneratorFactory(ladder, root)
    effective: EffectiveConfig | None = None
    if variant_engine is None:
        effective = build_effective_config(
            ladder=ladder,
            variant_name=pinned_variant,
            retrieval=cfg,
            root=root,
            prompts=factory.prompt_set(pinned_variant),
            seed=ladder.sampling.seeds[0],
            device=device,
            load_in_4bit=load_in_4bit,
            reranker_device=(
                reranker_device if ladder.reranker is not None else None
            ),
            retrieval_config_path=str(config_path),
        )
    pool: RetrieverPool | MappingPool
    pool = MappingPool(retrievers) if retrievers is not None else RetrieverPool(cfg)
    meta: Mapping[str, DocMeta] | None = doc_meta
    gen = generator or StubGenerator()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(title="PokeRAG API", version="0.1.0", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.pool = pool
    app.state.generator = gen
    app.state.reranker = reranker
    app.state.planner = planner
    app.state.variant = pinned_variant
    app.state.variant_engine = variant_engine
    app.state.tools = list(tools)
    app.state.temporal = temporal
    app.state.filter_enabled = filter_enabled
    app.state.retrieval_enabled = retrieval_enabled
    app.state.sufficiency = sufficiency
    app.state.retrieval_retry = retrieval_retry
    app.state.doc_meta = meta
    app.state.title_matcher = None
    app.state.ladder = ladder
    app.state.ladder_root = root
    app.state.effective = effective
    app.state.generator_factory = factory

    def document_meta() -> Mapping[str, DocMeta]:
        if app.state.doc_meta is None:
            app.state.doc_meta = load_doc_meta(cfg.index_config())
        return app.state.doc_meta

    def title_matcher() -> TitleMatcher:
        if app.state.title_matcher is None:
            app.state.title_matcher = TitleMatcher.from_snapshot(
                cfg.index_config().snapshot_dir
            )
        return app.state.title_matcher

    def allows_filter(variant: str | None) -> bool:
        """Metadata filters apply to B3-B6 only, per the ladder."""
        return bool(filter_enabled) and str(variant) not in FILTER_BLOCKED_VARIANTS

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        retriever = pool.get(cfg.strategy)
        index_cfg = cfg.index_config()
        return HealthResponse(
            status="ok",
            snapshot=cfg.index_config().snapshot,
            index_version=retriever.index_version,
            strategy=retriever.strategy,
            collection=retriever.collection,
            generator="qwen-b0-b4" if app.state.variant_engine is not None else gen.name,
            variant=app.state.variant,
            modes=list(MODES),
            tools=list(app.state.tools),
            temporal=bool(app.state.temporal),
            filter=allows_filter(app.state.variant),
            sufficiency=bool(app.state.sufficiency),
            retry=bool(app.state.retrieval_retry),
            pinned=app.state.variant_engine is None,
            qdrant=index_cfg.qdrant.url or "embedded",
            dense_search=(
                "exact" if cfg.dense_search.exact else "ann"
            ),
        )

    @app.get("/api/search", response_model=SearchResponse)
    def search(
        q: str = Query(..., min_length=1, max_length=2000),
        mode: str = "hybrid",
        strategy: str | None = None,
        k: int | None = Query(default=None, ge=1, le=50),
        types: list[str] | None = Query(default=None),
        generation: list[int] | None = Query(default=None),
        doc_id: list[str] | None = Query(default=None),
        heading: str | None = None,
    ) -> SearchResponse:
        _check_mode(mode)
        chosen = strategy or cfg.strategy
        retriever = pool.get(chosen)
        filters = (
            _filter_from_query(types, generation, doc_id, heading)
            if allows_filter(app.state.variant)
            else None
        )
        if mode == "off" or not retrieval_enabled:
            hits: list[Hit] = []
            mode = "off"
        else:
            hits = retriever.search(
                q,
                mode=mode,
                top_k=k or cfg.top_k,
                **_search_kwargs(filters),
            )
        citations = [
            _citation(index, hit, document_meta())
            for index, hit in enumerate(hits, start=1)
        ]
        return SearchResponse(
            query=q,
            mode=mode,
            strategy=chosen,
            citations=citations,
            filters=filters.as_dict() if filters is not None else None,
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        engine = app.state.variant_engine
        if engine is not None:
            engine_filters = (
                _filter_from_model(request.settings.filter)
                if allows_filter(request.settings.variant)
                else None
            )
            recorder = (
                engine.start_trace(
                    request.settings.variant, query_id=uuid.uuid4().hex
                )
                if request.include_trace
                else None
            )
            if hasattr(engine, "execute"):
                result = engine.execute(
                    request.settings.variant,
                    request.message,
                    engine_filters,
                    recorder=recorder,
                )
                answer, hits = result.answer, list(result.hits)
            else:
                answer, hits = engine.answer(
                    request.settings.variant, request.message, engine_filters
                )
            refs = CitationBuilder.display_fallback(
                answer, hits, enabled=not answer.abstained
            )
            citations = _citations_from_refs(refs, hits, document_meta())
            if recorder is not None:
                model_refs = CitationBuilder.model_citations(answer, hits)
                fallback_refs = () if model_refs else CitationBuilder.retrieved(hits[:1])
                recorder.trace.citations_detail = CitationsDetail(
                    retrieved=list(CitationBuilder.retrieved(hits)),
                    model=list(model_refs),
                    display_fallback=list(fallback_refs) if not answer.abstained else [],
                )
                recorder.trace.citations = list(model_refs)
            message = ChatMessage(
                id=uuid.uuid4().hex,
                text=answer.text,
                createdAt=int(time.time() * 1000),
                citations=citations,
                settings=request.settings,
                pending=False,
                variant=request.settings.variant,
            )
            return ChatResponse(
                message=message,
                trace=(
                    recorder.trace.model_dump(mode="json")
                    if recorder is not None
                    else None
                ),
            )

        filters = (
            _filter_from_model(request.settings.filter)
            if allows_filter(app.state.variant)
            else None
        )
        pipeline = ExecutionPipeline(
            RetrievalPipeline(pool.get, reranker, title_matcher()),
            app.state.generator_factory,
        )
        if (
            app.state.effective.corpus.get("index_version") is None
            and app.state.effective.retrieval["mode"] != "off"
        ):
            strategy = str(app.state.effective.retrieval["strategy"])
            retriever = pool.get(strategy)
            app.state.effective = app.state.effective.model_copy(
                update={
                    "corpus": {
                        **app.state.effective.corpus,
                        "index_version": retriever.index_version,
                    }
                }
            )
        query_id = uuid.uuid4().hex
        recorder = (
            TraceRecorder(
                variant=app.state.effective.variant,
                canonical=app.state.effective.canonical,
                effective_config=app.state.effective.model_dump(),
                query_id=query_id,
            )
            if request.include_trace
            else None
        )
        result = pipeline.run(
            request.message,
            app.state.effective,
            gen,
            filters=filters,
            query_id=query_id,
            recorder=recorder,
        )
        answer = result.answer
        refs = CitationBuilder.display_fallback(
            answer, result.hits, enabled=not answer.abstained
        )
        citations = _citations_from_refs(refs, result.hits, document_meta())
        if recorder is not None:
            model_refs = CitationBuilder.model_citations(answer, result.hits)
            fallback_refs = (
                () if model_refs else CitationBuilder.retrieved(result.hits[:1])
            )
            recorder.trace.citations_detail = CitationsDetail(
                retrieved=list(CitationBuilder.retrieved(result.hits)),
                model=list(model_refs),
                display_fallback=(
                    list(fallback_refs) if not answer.abstained else []
                ),
            )
            recorder.trace.citations = list(model_refs)
        hits = list(result.hits)
        retrieval_trace = (
            {
                "attempts": (
                    len(result.retrieval.attempts)
                    if result.retrieval.attempts
                    else (2 if result.retrieval.retried else 1)
                ),
                "retry_triggered": result.retrieval.retried,
                "sufficiency": [
                    item.model_dump() for item in result.retrieval.attempts
                ],
                "titles": list(result.retrieval.titles),
            }
            if app.state.effective is not None
            and app.state.effective.sufficiency
            and app.state.effective.sufficiency.get("enabled")
            else None
        )

        message = ChatMessage(
            id=uuid.uuid4().hex,
            text=answer.text,
            createdAt=int(time.time() * 1000),
            citations=citations,
            toolCalls=list(answer.tool_trace),
            authorization=answer.authorization_summary,
            temporal=answer.temporal,
            verification=answer.verification,
            retrieval=retrieval_trace,
            settings=request.settings,
            pending=False,
        )
        return ChatResponse(
            message=message,
            trace=(
                recorder.trace.model_dump(mode="json") if recorder is not None else None
            ),
        )

    return app
