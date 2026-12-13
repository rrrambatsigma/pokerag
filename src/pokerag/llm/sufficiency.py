"""Evidence sufficiency for B4.

B4 must decide whether the retrieved evidence is worth generating from, and it
must be able to retry retrieval once when it is not. A model-based judge would
load the generator before the reranker is released, so the score here uses two
signals that are already available:

* **corpus title match**: does the question name a page that exists? A model
  cannot answer "type of Togekiss" from the Togepi page, even though the name
  appears in an evolution sentence.
* **reranker confidence**: the cross-encoder score of the best passage.

The score is `reranker_top1` when a title matches, and half of it when none
does. It is a heuristic, not a calibrated probability; every prediction stores
it so a bad threshold can be diagnosed. It never abstains by itself: a low score
only triggers one wider retrieval, and the generator plus verifier still decide.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pokerag.retrieval.types import Hit

WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalise(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return " ".join(WORD.findall(folded))


@dataclass(frozen=True)
class TitleMatcher:
    """Whole-word match of corpus page titles against a question."""

    titles: tuple[str, ...]

    @classmethod
    def from_snapshot(cls, snapshot_dir: Path) -> "TitleMatcher":
        import pyarrow.parquet as pq

        rows = pq.read_table(snapshot_dir / "documents.parquet", columns=["title"]).to_pylist()
        names = {normalise(str(row["title"]).replace(" (Pokémon)", "")) for row in rows}
        # Longest first so "Mewtwo" wins over "Mew" when both could match.
        return cls(tuple(sorted((name for name in names if name), key=len, reverse=True)))

    def matches(self, question: str) -> tuple[str, ...]:
        folded = f" {normalise(question)} "
        found: list[str] = []
        for title in self.titles:
            if f" {title} " in folded:
                found.append(title)
        return tuple(found)


def evidence_sufficiency(
    hits: Sequence[Hit],
    matcher: TitleMatcher | None = None,
    *,
    question: str | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Return ``(score, matched_titles)`` for one query's evidence."""
    if not hits:
        return 0.0, ()
    matched = matcher.matches(question) if matcher and question else ()
    confidence = float(hits[0].score) if hits else 0.0
    confidence = max(0.0, min(1.0, confidence))
    factor = 1.0 if matched else 0.5
    return round(confidence * factor, 4), matched
