"""One query in, one ranked list out.

The pipeline runs dense and/or BM25 for the same query, fuses the rankings with
RRF, then joins every hit to the chunk text so the result can be cited. It
never writes anything: the Qdrant collections and the BM25 files are read-only
inputs produced by the index stage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qdrant_client import QdrantClient

from pokerag.core.logging import get_logger
from pokerag.index.config import STRATEGIES, IndexConfig
from pokerag.retrieval.bm25 import Bm25Retriever
from pokerag.retrieval.checks import verify_bm25_alignment, verify_manifest, verify_points
from pokerag.retrieval.config import RetrievalConfig
from pokerag.retrieval.corpus import load_chunks
from pokerag.retrieval.dense import DenseRetriever
from pokerag.retrieval.document_meta import DocMeta, load_doc_meta
from pokerag.retrieval.filters import MetadataFilter
from pokerag.retrieval.fuse import rrf
from pokerag.retrieval.types import ChunkText, Hit, RawHit, MODES

logger = get_logger("pokerag.retrieval.pipeline")

# A post-filter can only keep candidates that retrieval already nominated, so
# the pool is widened when metadata constraints are active. The value is
# deliberately conservative: 100 candidates still fit a local Qdrant query and
# give rare type/generation filters room to survive.
FILTER_CANDIDATES = 100


class Retriever:
    """Query-ready view over one strategy's dense and BM25 indexes."""

    def __init__(
        self,
        cfg: RetrievalConfig,
        index_cfg: IndexConfig | None = None,
        strategy: str | None = None,
        embedder=None,
        client: QdrantClient | None = None,
        table: dict[str, ChunkText] | None = None,
        doc_meta: Mapping[str, DocMeta] | None = None,
    ) -> None:
        self.cfg = cfg
        self.index = index_cfg or cfg.index_config()
        self.strategy = strategy or cfg.strategy
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategi tidak dikenal: {self.strategy}; pilihan: {list(STRATEGIES)}")

        self.manifest = verify_manifest(self.index, self.strategy)
        self.table = table if table is not None else load_chunks(self.index, self.strategy)
        self._doc_meta = doc_meta
        self._dense = DenseRetriever(
            self.index,
            self.strategy,
            embedder=embedder,
            client=client,
            exact=self.cfg.dense_search.exact,
        )
        self._bm25: Bm25Retriever | None = None
        self._dense_checked = False
        self._bm25_checked = False

    @property
    def doc_meta(self) -> Mapping[str, DocMeta]:
        """Document metadata, loaded only when a filter needs it."""
        if self._doc_meta is None:
            self._doc_meta = load_doc_meta(self.index)
        return self._doc_meta

    # -- lazily opened retrievers -------------------------------------------

    def _dense_retriever(self) -> DenseRetriever:
        if not self._dense_checked:
            verify_points(self._dense.client, self.index, self.strategy, len(self.table))
            self._dense_checked = True
        return self._dense

    def _bm25_retriever(self) -> Bm25Retriever:
        if self._bm25 is None:
            verify_bm25_alignment(self.index, self.strategy, list(self.table))
            self._bm25 = Bm25Retriever(self.index, self.strategy)
            if self._bm25.chunk_ids != list(self.table):
                # Belt and braces: the loader and the guard must agree.
                raise RuntimeError("urutan chunk id BM25 berubah setelah dimuat")
            self._bm25_checked = True
        return self._bm25

    # -- query ---------------------------------------------------------------

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
        observer=None,
    ) -> list[Hit]:
        """Rank chunks for ``query``; ``mode`` is dense, bm25 or hybrid.

        ``filters`` is applied to the candidate lists before fusion/reranking.
        An empty filter is a no-op, so callers can pass a query-level filter
        without changing the unfiltered path.
        """
        if not query.strip():
            raise ValueError("query kosong")
        if mode not in MODES:
            raise ValueError(f"mode tidak dikenal: {mode}; pilihan: {list(MODES)}")
        k = self.cfg.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top_k harus >= 1")

        active_filter = filters if filters is not None and not filters.is_empty else None
        dense_depth = self.cfg.top_dense
        bm25_depth = self.cfg.top_bm25
        if active_filter is not None:
            # A post-filter cannot recover a chunk retrieval never nominated.
            # Widen both lists before filtering, but never ask for more rows
            # than the snapshot contains.
            requested = min(max(k * 4, FILTER_CANDIDATES), len(self.table))
            requested = max(1, requested)
            dense_depth = max(dense_depth, requested)
            bm25_depth = max(bm25_depth, requested)

        dense_hits: list[RawHit] = []
        bm25_hits: list[RawHit] = []
        if mode in ("dense", "hybrid"):
            dense_hits = self._dense_retriever().search(query, dense_depth)
            if observer is not None:
                observer.dense(dense_depth, dense_hits)
        if mode in ("bm25", "hybrid"):
            bm25_hits = self._bm25_retriever().search(query, bm25_depth)
            if observer is not None:
                observer.bm25(bm25_depth, bm25_hits)

        if active_filter is not None:
            dense_before = list(dense_hits)
            bm25_before = list(bm25_hits)
            dense_hits = self._filter_raw(dense_hits, active_filter)
            bm25_hits = self._filter_raw(bm25_hits, active_filter)
            if observer is not None:
                if mode in ("dense", "hybrid"):
                    observer.filtered(
                        "dense",
                        dense_before,
                        dense_hits,
                        [hit.chunk_id for hit in dense_hits],
                    )
                if mode in ("bm25", "hybrid"):
                    observer.filtered(
                        "bm25",
                        bm25_before,
                        bm25_hits,
                        [hit.chunk_id for hit in bm25_hits],
                    )

        if mode == "hybrid":
            hits, fused = self._from_fusion(dense_hits, bm25_hits, k, observer=observer)
            if observer is not None:
                observer.selected([hit.chunk_id for hit in fused[:k]])
            return hits
        if mode == "dense":
            hits = self._from_single(dense_hits, "dense", k)
        else:
            hits = self._from_single(bm25_hits, "bm25", k)
        if observer is not None:
            observer.selected([hit.chunk_id for hit in hits])
        return hits

    def _filter_raw(
        self, hits: Sequence[RawHit], filters: MetadataFilter
    ) -> list[RawHit]:
        """Keep only candidates whose chunk metadata satisfies the filter."""
        kept: list[RawHit] = []
        for hit in hits:
            chunk = self.table.get(hit.chunk_id)
            if chunk is None:
                raise RuntimeError(
                    f"hasil retrieval memuat chunk_id {hit.chunk_id} yang tidak ada di parquet "
                    f"`{self.strategy}`; index dan snapshot tidak sinkron"
                )
            meta = self.doc_meta.get(chunk.doc_id)
            if filters.matches(chunk.doc_id, meta, chunk.heading_path):
                kept.append(hit)
        return kept

    def _from_single(self, hits: Sequence[RawHit], source: str, top_k: int) -> list[Hit]:
        return [
            self._hit(
                hit.chunk_id,
                score=hit.score,
                rank=rank,
                source=source,
                ranks={source: rank},
            )
            for rank, hit in enumerate(hits[:top_k], start=1)
        ]

    def _from_fusion(
        self,
        dense_hits: Sequence[RawHit],
        bm25_hits: Sequence[RawHit],
        top_k: int,
        *,
        observer=None,
    ) -> tuple[list[Hit], list]:
        fused = rrf(
            [[hit.chunk_id for hit in dense_hits], [hit.chunk_id for hit in bm25_hits]],
            k=self.cfg.rrf_k,
            weights=self.cfg.weights,
            sources=["dense", "bm25"],
        )
        selected = fused[:top_k]
        hits = [
            self._hit(item.chunk_id, score=item.score, rank=rank, source="hybrid", ranks=item.ranks)
            for rank, item in enumerate(selected, start=1)
        ]
        if observer is not None:
            observer.fused(fused, selected)
        return hits, selected

    def _hit(
        self,
        chunk_id: str,
        score: float,
        rank: int,
        source: str,
        ranks: dict[str, int],
    ) -> Hit:
        chunk = self.table.get(chunk_id)
        if chunk is None:
            raise RuntimeError(
                f"hasil retrieval memuat chunk_id {chunk_id} yang tidak ada di parquet "
                f"`{self.strategy}`; index dan snapshot tidak sinkron"
            )
        return Hit(
            chunk_id=chunk.chunk_id,
            score=score,
            rank=rank,
            source=source,
            doc_id=chunk.doc_id,
            text=chunk.text,
            heading_path=chunk.heading_path,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            url=chunk.url,
            ranks=dict(ranks),
        )

    # -- lifecycle -----------------------------------------------------------

    def check(self) -> dict:
        """Verify manifest, point count and BM25 alignment without embedding."""
        points = verify_points(self._dense.client, self.index, self.strategy, len(self.table))
        bm25 = self._bm25_retriever()
        return {
            "collection": self.collection,
            "index_version": self.index_version,
            "chunks": len(self.table),
            "points": points,
            "bm25_chunks": len(bm25.chunk_ids),
            "ok": True,
        }

    @property
    def collection(self) -> str:
        return self.index.collection_name(self.strategy)

    @property
    def index_version(self) -> str:
        return str(self.manifest.get("index_version", ""))

    def close(self) -> None:
        self._dense.close()

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
