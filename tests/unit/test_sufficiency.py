"""B4 evidence sufficiency and adaptive retrieval, offline."""

from __future__ import annotations

from pokerag.retrieval.adaptive import retrieve_adaptive
from pokerag.retrieval.sufficiency import assess, content_terms
from pokerag.retrieval.types import Hit


def hit(chunk_id: str, text: str, rank: int = 1) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        score=1.0,
        rank=rank,
        source="hybrid",
        doc_id="d1",
        text=text,
        heading_path=["Biology"],
        char_start=0,
        char_end=len(text),
        url="",
    )


def test_content_terms_drop_question_words() -> None:
    assert content_terms("What type is Charizard?") == ("type", "charizard")
    assert content_terms("Are Treecko and Mudkip both in the Monster egg group?") == (
        "treecko",
        "mudkip",
        "monster",
        "egg",
        "group",
    )


def test_assess_sufficient_and_missing_terms() -> None:
    good = assess("What type is Charizard?", [hit("c1", "Charizard is a dual-type Fire/Flying.")])
    bad = assess("What type is Charizard?", [hit("c1", "Bulbasaur is Grass.")])

    assert good.sufficient is True
    assert good.score == 1.0
    assert bad.sufficient is False
    assert "charizard" in bad.missing_terms


def test_empty_hits_are_insufficient() -> None:
    result = assess("What type is Charizard?", [])
    assert result.sufficient is False
    assert result.score == 0.0


def test_adaptive_retries_once_with_a_wider_pool() -> None:
    calls: list[int] = []

    def search(query: str, top_k: int, **kwargs):
        calls.append(top_k)
        if len(calls) == 1:
            return [hit("c1", "Bulbasaur is Grass.")]
        return [hit("c2", "Charizard is a dual-type Fire/Flying.")]

    result = retrieve_adaptive(
        question="What type is Charizard?",
        subqueries=["What type is Charizard?"],
        search=search,
        rerank=None,
        top_k=1,
        candidate_k=1,
        threshold=0.6,
        max_retries=1,
    )

    assert result.retry_triggered is True
    assert result.attempts == 1
    assert result.sufficiency.sufficient is True
    assert result.hits[0].chunk_id == "c2"
    assert len(calls) == 2
    assert calls[1] > calls[0]


def test_adaptive_can_disable_retry() -> None:
    result = retrieve_adaptive(
        question="What type is Charizard?",
        subqueries=["What type is Charizard?"],
        search=lambda query, top_k, **kwargs: [hit("c1", "Bulbasaur is Grass.")],
        rerank=None,
        top_k=1,
        candidate_k=1,
        max_retries=0,
    )

    assert result.retry_triggered is False
    assert result.sufficiency.sufficient is False
    assert "term belum tercakup" in result.sufficiency.reason

