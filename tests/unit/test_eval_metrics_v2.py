from __future__ import annotations

import pytest

from pokerag.eval.metrics import evaluate_gold, score_query
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan
from pokerag.retrieval.types import Hit


def gold() -> GoldQuery:
    return GoldQuery(
        query_id="q1",
        query="question",
        slice="multi_hop",
        answerable=True,
        gold=(
            GoldDoc("d1", (GoldSpan(0, 10, level=2),)),
            GoldDoc("d2", (GoldSpan(20, 30, level=1),)),
        ),
        annotators=("A",),
    )


def hit(rank: int, doc_id: str, start: int, end: int, chunk_id: str | None = None) -> Hit:
    return Hit(
        chunk_id=chunk_id or f"c{rank}",
        score=1.0,
        rank=rank,
        source="stub",
        doc_id=doc_id,
        text="",
        heading_path=[],
        char_start=start,
        char_end=end,
        url="",
    )


def test_precision_graded_ndcg_and_span_coverage() -> None:
    hits = [
        hit(1, "d1", 0, 5),
        hit(2, "d2", 20, 30),
        hit(3, "d1", 5, 10),
    ]
    scores = score_query(hits, gold(), [1, 2, 3])

    assert scores["doc_precision@1"] == 1.0
    assert scores["doc_precision@2"] == 1.0
    assert scores["doc_precision@3"] == pytest.approx(2 / 3)
    assert scores["doc_ndcg_graded@1"] == 1.0
    assert scores["span_hit@1"] == 0.5
    assert scores["span_overlap@1"] == 0.25
    assert scores["span_cover@1"] == 0.0
    assert scores["span_overlap@2"] == pytest.approx(0.75)
    assert scores["span_cover@2"] == 0.5
    assert scores["span_overlap@3"] == 1.0
    assert scores["span_cover@3"] == 1.0


def test_duplicate_chunks_are_deduplicated() -> None:
    hits = [
        hit(1, "d1", 0, 10, chunk_id="same"),
        hit(2, "d1", 0, 10, chunk_id="same"),
    ]
    scores = score_query(hits, gold(), [2])
    assert scores["doc_precision@2"] == 0.5


def test_unanswerable_is_excluded_not_zero() -> None:
    unanswerable = GoldQuery("q2", "none", "unanswerable", False, (), ("A",))
    answerable = GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d1", (GoldSpan(0, 10),)),), ("A",))

    class Stub:
        def search(self, query: str, mode: str, top_k: int):
            return [hit(1, "d1", 0, 10)]

    result = evaluate_gold(Stub(), [answerable, unanswerable], modes=["dense"], ks=[5])
    assert result["usable"] == 1
    assert result["unanswerable"] == 1
    assert result["modes"]["dense"]["summary"]["doc_recall@5"] == 1.0


def test_hybrid_and_hybrid_rerank_receive_same_candidate_depth() -> None:
    class Recorder:
        def __init__(self):
            self.depths = []
            self.hits = [
                hit(index + 1, "d1", 0, 10, chunk_id=f"c{index}")
                for index in range(20)
            ]

        def search(self, query: str, mode: str, top_k: int):
            self.depths.append(top_k)
            return self.hits[:top_k]

    rerank_inputs = []

    def rerank(query, hits, top_k):
        rerank_inputs.append([item.chunk_id for item in hits])
        return list(hits)[:top_k]

    plain = Recorder()
    reranked = Recorder()
    evaluate_gold(plain, [gold()], modes=["hybrid"], ks=[5, 10], candidate_k=20)
    evaluate_gold(reranked, [gold()], modes=["hybrid"], ks=[5, 10], candidate_k=20, rerank=rerank, rerank_candidates=20)
    assert plain.depths == [20]
    assert reranked.depths == [20]
    assert rerank_inputs[0] == [item.chunk_id for item in plain.hits]
