"""Deterministic fact extraction for SFT v2.

The v1 extractor concatenated every ``evolves into`` match in the lead sentence,
which produced second-stage claims that the rendered evidence did not support.
This module extracts one direct evolution edge only, with an explicit method and
condition. Ambiguous, branching, or regional clauses are skipped.

It reuses :class:`pokerag.sft.facts.Fact` so provenance and the existing lexical
gates keep working. For evolution, ``values`` is ``(target, method, condition)``.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from pokerag.sft.facts import (
    CATCH_RATE,
    CATCH_RE,
    DUAL_TYPE_RE,
    EGG_GROUP,
    EGG_RE,
    EVOLUTION,
    SINGLE_TYPE_RE,
    TYPE,
    Chunk,
    Fact,
)

LEVEL_RE = re.compile(
    r"evolves into ([A-Z][A-Za-z0-9♀♂.'’\- ]*?) starting at level (\d+)"
)
ITEM_RE = re.compile(
    r"evolves into ([A-Z][A-Za-z0-9♀♂.'’\- ]*?) when exposed to (?:a|an) ([A-Z][A-Za-z ]+?)(?:[.,]|$)"
)
FRIEND_RE = re.compile(
    r"evolves into ([A-Z][A-Za-z0-9♀♂.'’\- ]*?) when leveled up with high friendship"
)
TRADE_RE = re.compile(r"evolves into ([A-Z][A-Za-z0-9♀♂.'’\- ]*?) when traded")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
REGIONAL = re.compile(
    r"\b(Alolan|Galarian|Hisuian|Paldean|regional form|In Alola|In Galar|In Hisui|In Paldea)\b",
    re.IGNORECASE,
)
AMBIGUOUS = re.compile(r"\b(one of|either|or another|depending on)\b", re.IGNORECASE)


def _infobox(chunks: Iterable[Chunk]) -> str:
    return "\n".join(text for path, text in chunks if list(path) == ["Infobox"])


def _lead(chunks: Iterable[Chunk]) -> str:
    return "\n".join(text for path, text in chunks if not list(path))


def _evolution(entity: str, lead: str) -> tuple[str, str, str] | None:
    starts = re.compile(rf"^(?:{re.escape(entity)}|It) evolves into ")
    for sentence in SENTENCE_SPLIT.split(lead):
        if "evolves into" not in sentence or REGIONAL.search(sentence) or AMBIGUOUS.search(sentence):
            continue
        if not starts.search(sentence):
            continue
        for pattern, method in (
            (LEVEL_RE, "level"),
            (ITEM_RE, "item"),
            (FRIEND_RE, "friendship"),
            (TRADE_RE, "trade"),
        ):
            match = pattern.search(sentence)
            if match:
                target = match.group(1).strip().rstrip(".,")
                condition = match.group(2).strip() if method == "level" or method == "item" else ""
                if not target or target == "another Pokémon":
                    return None
                return target, method, condition
        # A clause we cannot bind unambiguously is skipped.
        return None
    return None


def extract(entity: str, doc_id: str, revid: int, chunks: Sequence[Chunk]) -> list[Fact]:
    lead = _lead(chunks)
    box = _infobox(chunks)
    facts: list[Fact] = []

    match = DUAL_TYPE_RE.search(lead)
    if match:
        facts.append(Fact(TYPE, entity, doc_id, revid, "Lead", (match.group(1), match.group(2))))
    else:
        match = SINGLE_TYPE_RE.search(lead)
        if match:
            facts.append(Fact(TYPE, entity, doc_id, revid, "Lead", (match.group(1),)))

    match = CATCH_RE.search(box)
    if match:
        facts.append(Fact(CATCH_RATE, entity, doc_id, revid, "Infobox", (match.group(1), match.group(2))))

    match = EGG_RE.search(box)
    if match:
        groups = tuple(part.strip() for part in match.group(1).split(" and ") if part.strip())
        if groups:
            facts.append(Fact(EGG_GROUP, entity, doc_id, revid, "Infobox", groups))

    evolution = _evolution(entity, lead)
    if evolution:
        facts.append(Fact(EVOLUTION, entity, doc_id, revid, "Lead", evolution))

    return facts


def verify(fact: Fact, chunks: Sequence[Chunk]) -> Fact | None:
    for candidate in extract(fact.entity, fact.doc_id, fact.revid, chunks):
        if candidate.kind == fact.kind and candidate.values == fact.values:
            return candidate
    return None
