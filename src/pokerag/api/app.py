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
    mode_for,
)
from pokerag.llm.base import Generator
from pokerag.llm.planner import plan_subqueries
from pokerag.llm.stub import StubGenerator
from pokerag.llm.sufficiency import TitleMatcher, evidence_sufficiency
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


def _citations(
    hits: Sequence[Hit],
    cited: Sequence[str],
    meta: Mapping[str, DocMeta],
    *,
    fallback: bool = False,
) -> list[Citation]:
    if not cited and fallback and hits:
        cited = (hits[0].chunk_id,)
    by_id = {hit.chunk_id: hit for hit in hits}
    citations: list[Citation] = []
    for chunk_id in cited:
        hit = by_id.get(chunk_id)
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
    app.state.variant = variant_name or "stub"
    app.state.variant_engine = variant_engine
    app.state.tools = list(tools)
    app.state.temporal = temporal
    app.state.filter_enabled = filter_enabled
    app.state.retrieval_enabled = retrieval_enabled
    app.state.sufficiency = sufficiency
    app.state.retrieval_retry = retrieval_retry
    app.state.doc_meta = meta
    app.state.title_matcher = None
    app.state.title_matcher = None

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
            answer, hits = engine.answer(
                request.settings.variant, request.message, engine_filters
            )
            citations = (
                []
                if answer.abstained
                else _citations(
                    hits,
                    answer.cited_chunk_ids,
                    document_meta(),
                    fallback=not answer.abstained,
                )
            )
            message = ChatMessage(
                id=uuid.uuid4().hex,
                text=answer.text,
                createdAt=int(time.time() * 1000),
                citations=citations,
                settings=request.settings,
                pending=False,
                variant=request.settings.variant,
            )
            return ChatResponse(message=message)

        mode = mode_for(request.settings) if retrieval_enabled else "off"
        retriever = pool.get(request.settings.strategy)
        filters = (
            _filter_from_model(request.settings.filter)
            if allows_filter(app.state.variant)
            else None
        )
        hits: list[Hit] = []
        retrieval_trace = None
        if mode != "off":
            subqueries = (
                plan_subqueries(request.message) if planner else [request.message]
            )
            candidate_k = (
                max(request.settings.topK, 20) if reranker is not None else request.settings.topK
            )
            search_kwargs = _search_kwargs(filters)
            candidates: list[Hit] = []
            seen: set[str] = set()
            for subquery in subqueries:
                for hit in retriever.search(
                    subquery, mode=mode, top_k=candidate_k, **search_kwargs
                ):
                    if hit.chunk_id not in seen:
                        seen.add(hit.chunk_id)
                        candidates.append(hit)
            hits = (
                reranker.rerank(request.message, candidates, request.settings.topK)
                if reranker is not None
                else candidates[: request.settings.topK]
            )
            if sufficiency and reranker is not None:
                score, titles = evidence_sufficiency(
                    hits, title_matcher(), question=request.message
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
                if score < sufficiency_threshold and retrieval_retry:
                    retried = True
                    seen_ids = {hit.chunk_id for hit in candidates}
                    wider: list[Hit] = []
                    for subquery in subqueries:
                        for hit in retriever.search(
                            subquery,
                            mode=mode,
                            top_k=candidate_k * sufficiency_retry_factor,
                            **search_kwargs,
                        ):
                            if hit.chunk_id not in seen_ids:
                                seen_ids.add(hit.chunk_id)
                                wider.append(hit)
                    if wider:
                        hits = reranker.rerank(
                            request.message,
                            candidates + wider,
                            request.settings.topK,
                        )
                        score, titles = evidence_sufficiency(
                            hits, title_matcher(), question=request.message
                        )
                        attempts.append(
                            {
                                "attempt": 2,
                                "score": score,
                                "threshold": sufficiency_threshold,
                                "sufficient": score >= sufficiency_threshold,
                            }
                        )
                retrieval_trace = {
                    "attempts": 2 if retried else 1,
                    "retry_triggered": retried,
                    "sufficiency": attempts,
                    "titles": list(titles),
                }

        answer = gen.generate(request.message, hits)
        citations = (
            []
            if answer.abstained or not retrieval_enabled
            else _citations(
                hits,
                answer.cited_chunk_ids,
                document_meta(),
                fallback=not answer.abstained,
            )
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
        return ChatResponse(message=message)

    return app
