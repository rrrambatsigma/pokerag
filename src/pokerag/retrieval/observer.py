"""Per-subquery retrieval observations collected without rerunning a search."""

from __future__ import annotations

from dataclasses import dataclass, field

from pokerag.retrieval.types import Fused, RawHit


@dataclass
class SourceObservation:
    requested: int
    hits: list[RawHit] = field(default_factory=list)


@dataclass
class FilterObservation:
    before: list[RawHit] = field(default_factory=list)
    after: list[RawHit] = field(default_factory=list)


@dataclass
class RerankObservation:
    device: str | None
    dtype: str | None
    input_hits: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    sorted_full: list = field(default_factory=list)
    selected: list = field(default_factory=list)


@dataclass
class SubqueryObservation:
    text: str
    dense: SourceObservation | None = None
    bm25: SourceObservation | None = None
    dense_filter: FilterObservation | None = None
    bm25_filter: FilterObservation | None = None
    fused_full: list[Fused] | None = None
    fused_selected: list[Fused] | None = None
    selected_ids: list[str] = field(default_factory=list)


class RetrievalObserver:
    """Mutable collector; one instance per subquery execution."""

    def __init__(self, text: str) -> None:
        self.data = SubqueryObservation(text=text)

    def dense(self, requested: int, hits: list[RawHit]) -> None:
        self.data.dense = SourceObservation(requested=requested, hits=list(hits))

    def bm25(self, requested: int, hits: list[RawHit]) -> None:
        self.data.bm25 = SourceObservation(requested=requested, hits=list(hits))

    def filtered(
        self,
        source: str,
        before: list[RawHit],
        after: list[RawHit],
        kept_ids: list[str],
    ) -> None:
        observation = FilterObservation(before=list(before), after=list(after))
        if source == "dense":
            self.data.dense_filter = observation
        else:
            self.data.bm25_filter = observation

    def fused(self, full: list[Fused], selected: list[Fused]) -> None:
        self.data.fused_full = list(full)
        self.data.fused_selected = list(selected)

    def selected(self, ids: list[str]) -> None:
        self.data.selected_ids = list(ids)
