"""B3 metadata filtering in the retrieval pipeline, offline and tiny."""

from __future__ import annotations

from pathlib import Path

from pokerag.core.jsonl import write_jsonl
from pokerag.index.build import build_all
from pokerag.retrieval.config import RetrievalConfig
from pokerag.retrieval.document_meta import DocMeta
from pokerag.retrieval.eval import Qrel, evaluate, load_qrels
from pokerag.retrieval.filters import MetadataFilter
from pokerag.retrieval.pipeline import Retriever
from pokerag.retrieval.types import Hit, RawHit

from index_fixtures import FakeEmbedder, config, make_snapshot

META = {
    "d0": DocMeta(
        doc_id="d0",
        title="Bulbasaur",
        dex=1,
        types=("grass", "poison"),
        url="https://example.invalid/0",
    ),
    "d1": DocMeta(
        doc_id="d1",
        title="Charizard",
        dex=6,
        types=("fire", "flying"),
        url="https://example.invalid/1",
    ),
    "d2": DocMeta(
        doc_id="d2",
        title="Chikorita",
        dex=152,
        types=("grass",),
        url="https://example.invalid/2",
    ),
}


def built_index(root: Path) -> tuple:
    make_snapshot(root, n=3)
    cfg = config(root)
    embedder = FakeEmbedder()
    build_all(cfg, embedder=embedder)
    return cfg, embedder


def retrieval(root: Path) -> RetrievalConfig:
    return RetrievalConfig(
        index=str(root / "configs" / "index.yaml"),
        strategy="heading",
        top_dense=10,
        top_bm25=10,
        top_k=3,
    )


def retriever(root: Path) -> Retriever:
    index_cfg, embedder = built_index(root)
    return Retriever(
        retrieval(root),
        index_cfg=index_cfg,
        embedder=embedder,
        doc_meta=META,
    )


def test_type_filter_keeps_only_matching_documents(tmp_path: Path) -> None:
    with retriever(tmp_path) as ret:
        hits = ret.search(
            "grass poison",
            mode="hybrid",
            top_k=5,
            filters=MetadataFilter(types=("fire",)),
        )

    assert hits
    assert all(item.doc_id == "d1" for item in hits)


def test_generation_filter_uses_the_corpus_generation(tmp_path: Path) -> None:
    with retriever(tmp_path) as ret:
        gen1 = ret.search("grass", mode="bm25", filters=MetadataFilter(generations=(1,)))
        gen2 = ret.search("grass", mode="bm25", filters=MetadataFilter(generations=(2,)))

    assert {item.doc_id for item in gen1} == {"d0", "d1"}
    assert {item.doc_id for item in gen2} == {"d2"}


def test_empty_filter_is_identical_to_no_filter(tmp_path: Path) -> None:
    with retriever(tmp_path) as ret:
        plain = ret.search("grass poison", mode="hybrid")
        empty = ret.search(
            "grass poison", mode="hybrid", filters=MetadataFilter()
        )

    assert [item.chunk_id for item in plain] == [item.chunk_id for item in empty]


def test_filter_without_a_match_returns_empty(tmp_path: Path) -> None:
    with retriever(tmp_path) as ret:
        hits = ret.search(
            "grass", mode="hybrid", filters=MetadataFilter(types=("ghost",))
        )

    assert hits == []


def test_filter_widens_the_candidate_pool(tmp_path: Path) -> None:
    with retriever(tmp_path) as ret:
        class FakeBm25:
            chunk_ids = list(ret.table)

            def __init__(self) -> None:
                self.calls: list[int] = []

            def search(self, query: str, top_k: int) -> list[RawHit]:
                self.calls.append(top_k)
                return [
                    RawHit(chunk_id="h0", score=1.0),
                    RawHit(chunk_id="h1", score=0.9),
                    RawHit(chunk_id="h2", score=0.8),
                ]

            def close(self) -> None:
                return None

        fake = FakeBm25()
        ret._bm25 = fake
        ret._bm25_checked = True
        ret.search(
            "grass",
            mode="bm25",
            top_k=2,
            filters=MetadataFilter(types=("fire",)),
        )

    assert fake.calls[-1] > 2, "filter aktif harus memperbesar kandidat di atas top_k"


def test_qrels_can_carry_a_filter(tmp_path: Path) -> None:
    path = tmp_path / "qrels.jsonl"
    write_jsonl(
        path,
        [
            {
                "query_id": "q1",
                "query": "Which Fire-type?",
                "doc_id": "d1",
                "filter": {"types": ["fire"], "generation": 1},
            }
        ],
    )

    qrels = load_qrels(path)

    assert qrels[0].filters is not None
    assert qrels[0].filters.types == ("fire",)
    assert qrels[0].filters.generations == (1,)


def test_evaluate_can_toggle_filters_and_reports_compliance() -> None:
    class Stub:
        def __init__(self) -> None:
            self.filters: list[object] = []

        def search(self, query, mode="hybrid", top_k=5, filters=None):
            self.filters.append(filters)
            return [
                Hit(
                    chunk_id="h1",
                    score=1.0,
                    rank=1,
                    source="hybrid",
                    doc_id="d1",
                    text="Charizard is Fire/Flying.",
                    heading_path=["Biology"],
                    char_start=0,
                    char_end=10,
                    url="",
                )
            ]

    qrel = Qrel(
        query_id="q1",
        query="Which Fire-type?",
        doc_id="d1",
        filters=MetadataFilter(types=("fire",), generations=(1,)),
    )
    stub = Stub()

    result = evaluate(
        stub,
        [qrel],
        modes=["hybrid"],
        ks=[1],
        doc_meta=META,
    )

    assert stub.filters == [qrel.filters]
    assert result["modes"]["hybrid"]["summary"]["filter_compliance"] == 1.0
    assert result["modes"]["hybrid"]["summary"]["empty_rate"] == 0.0

    baseline = evaluate(
        stub,
        [qrel],
        modes=["hybrid"],
        ks=[1],
        apply_filters=False,
    )

    assert stub.filters[-1] is None
    assert baseline["apply_filters"] is False
