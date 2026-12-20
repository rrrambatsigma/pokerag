"""Lexical evidence-coverage diagnostic.

The score answers one narrow question: do the retrieved passages contain the
content terms the question asks about? It is intentionally lexical and cheap.
It is not the official sufficiency decision: ADR-0025 uses title match plus
reranker confidence in ``pokerag.llm.sufficiency``. This module is kept for
diagnostics and for the adaptive retrieval utility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pokerag.retrieval.types import Hit

STOPWORDS = frozenset(
    {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "does",
        "do",
        "did",
        "have",
        "has",
        "had",
        "can",
        "could",
        "both",
        "with",
        "from",
        "that",
        "this",
        "it",
        "its",
    }
)


@dataclass(frozen=True)
class Sufficiency:
    score: float
    threshold: float
    sufficient: bool
    missing_terms: tuple[str, ...]
    reason: str

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "threshold": self.threshold,
            "sufficient": self.sufficient,
            "missing_terms": list(self.missing_terms),
            "reason": self.reason,
        }


def content_terms(question: str) -> tuple[str, ...]:
    """Lowercase content words, preserving names and numbers, with duplicates removed."""
    terms: list[str] = []
    for raw in question.lower().replace("?", " ").replace(",", " ").split():
        term = "".join(char for char in raw if char.isalnum() or char in "-_")
        if len(term) < 2 or term in STOPWORDS:
            continue
        if term not in terms:
            terms.append(term)
    return tuple(terms)


def assess(
    question: str,
    hits: Sequence[Hit],
    *,
    threshold: float = 0.6,
    top_n: int = 5,
) -> Sufficiency:
    terms = content_terms(question)
    if not terms:
        return Sufficiency(1.0, threshold, True, (), "query tanpa term isi")
    if not hits:
        return Sufficiency(
            0.0,
            threshold,
            False,
            terms,
            "tidak ada evidence",
        )

    text = " ".join(hit.text.lower() for hit in hits[:top_n])
    missing = tuple(term for term in terms if term not in text)
    score = (len(terms) - len(missing)) / len(terms)
    sufficient = score >= threshold
    if sufficient:
        reason = "term query tercakup evidence"
    else:
        reason = f"term belum tercakup: {list(missing)}"
    return Sufficiency(score, threshold, sufficient, missing, reason)
