"""Evidence sufficiency: title matching and reranker confidence."""

from __future__ import annotations

from pokerag.llm.sufficiency import TitleMatcher, evidence_sufficiency, normalise
from pokerag.retrieval.types import Hit


def hit(score: float, text: str = "Cloyster is Water/Ice.") -> Hit:
    return Hit(
        chunk_id="c1",
        score=score,
        rank=1,
        source="rerank",
        doc_id="bulba:0000091",
        text=text,
        heading_path=[],
        char_start=0,
        char_end=len(text),
        url="",
    )


MATCHER = TitleMatcher(("cloyster", "mew", "mewtwo", "water 1"))


def test_normalise_strips_accents_and_punctuation():
    assert normalise("Pokémon Mewtwo!") == "pokemon mewtwo"


def test_title_match_uses_whole_words_and_longest_first():
    assert MATCHER.matches("What type is Mewtwo?") == ("mewtwo",)
    assert MATCHER.matches("What is the catch rate of Cloyster?") == ("cloyster",)
    assert MATCHER.matches("Are Slowbro and Golduck in Water 1?") == ("water 1",)


def test_score_is_halved_without_a_title_match():
    with_title, titles = evidence_sufficiency([hit(0.8)], MATCHER, question="What type is Cloyster?")
    without, none = evidence_sufficiency([hit(0.8)], MATCHER, question="What type is Togekiss?")
    assert with_title == 0.8
    assert titles == ("cloyster",)
    assert without == 0.4
    assert none == ()


def test_no_evidence_scores_zero():
    score, titles = evidence_sufficiency([], MATCHER, question="What type is Cloyster?")
    assert score == 0.0
    assert titles == ()


def test_score_is_clipped_to_one():
    score, _ = evidence_sufficiency([hit(1.4)], MATCHER, question="What type is Cloyster?")
    assert score == 1.0
