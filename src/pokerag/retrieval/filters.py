"""Structured metadata filters for retrieval (B3).

The vector payload deliberately stores only citation fields, not Pokémon
metadata, so B3 filters candidates after retrieval rather than inside Qdrant.
That keeps the frozen index untouched; the trade-off is documented in ADR-0022:
a rare filter can return fewer than ``top_k`` hits because the candidate pool is
finite.

A filter is intentionally explicit. The pipeline never guesses constraints from
the query text, so an experiment can say exactly which variable changed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pokerag.retrieval.document_meta import TYPES, DocMeta

GENERATIONS = (1, 2, 3)
TYPE_MODES = ("any", "all")


def generation_for_dex(dex: int | None) -> int | None:
    """Map a National Dex number to its generation for this corpus (I-III)."""
    if dex is None:
        return None
    if 1 <= dex <= 151:
        return 1
    if 152 <= dex <= 251:
        return 2
    if 252 <= dex <= 386:
        return 3
    return None


def _as_tuple(value: object) -> tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(value)
    return (value,)


@dataclass(frozen=True)
class MetadataFilter:
    """A conjunction of metadata constraints.

    ``types`` uses ``any`` by default (a dual-type page matches either type) and
    ``all`` when a query explicitly needs both. Every populated field must match;
    an empty filter is a no-op.
    """

    types: tuple[str, ...] = ()
    type_mode: Literal["any", "all"] = "any"
    generations: tuple[int, ...] = ()
    doc_ids: tuple[str, ...] = ()
    heading_contains: str | None = None

    def __post_init__(self) -> None:
        normalised_types = tuple(
            dict.fromkeys(
                str(value).strip().lower() for value in self.types if str(value).strip()
            )
        )
        unknown = [value for value in normalised_types if value not in TYPES]
        if unknown:
            raise ValueError(
                f"tipe tidak dikenal: {unknown}; pilihan: {sorted(TYPES)}"
            )
        if self.type_mode not in TYPE_MODES:
            raise ValueError(
                f"type_mode tidak dikenal: {self.type_mode}; pilihan: {list(TYPE_MODES)}"
            )

        generations = tuple(dict.fromkeys(int(value) for value in self.generations))
        unknown_generations = [value for value in generations if value not in GENERATIONS]
        if unknown_generations:
            raise ValueError(
                f"generasi tidak dikenal: {unknown_generations}; pilihan: {list(GENERATIONS)}"
            )

        doc_ids = tuple(
            dict.fromkeys(str(value).strip() for value in self.doc_ids if str(value).strip())
        )
        heading = self.heading_contains.strip() if self.heading_contains else None

        object.__setattr__(self, "types", normalised_types)
        object.__setattr__(self, "generations", generations)
        object.__setattr__(self, "doc_ids", doc_ids)
        object.__setattr__(self, "heading_contains", heading or None)

    @property
    def is_empty(self) -> bool:
        return not (self.types or self.generations or self.doc_ids or self.heading_contains)

    def matches(
        self,
        doc_id: str,
        meta: DocMeta | None,
        heading_path: Sequence[str],
    ) -> bool:
        """Whether one chunk passes every populated constraint."""
        if self.is_empty:
            return True

        if self.doc_ids and doc_id not in self.doc_ids:
            return False

        if self.types:
            if meta is None:
                return False
            available = set(meta.types)
            wanted = set(self.types)
            if self.type_mode == "all":
                if not wanted.issubset(available):
                    return False
            elif not wanted.intersection(available):
                return False

        if self.generations:
            generation = generation_for_dex(meta.dex if meta is not None else None)
            if generation not in self.generations:
                return False

        if self.heading_contains:
            needle = self.heading_contains.casefold()
            if not any(needle in part.casefold() for part in heading_path):
                return False

        return True

    def as_dict(self) -> dict:
        payload: dict = {}
        if self.types:
            payload["types"] = list(self.types)
            if self.type_mode != "any":
                payload["type_mode"] = self.type_mode
        if self.generations:
            payload["generations"] = list(self.generations)
        if self.doc_ids:
            payload["doc_ids"] = list(self.doc_ids)
        if self.heading_contains:
            payload["heading_contains"] = self.heading_contains
        return payload

    @classmethod
    def from_dict(cls, data: object) -> "MetadataFilter":
        """Build a filter from JSON/YAML with tolerant key names.

        Accepted aliases keep the API and qrels files readable without forcing
        every caller to know the internal dataclass spelling.
        """
        if data is None:
            return cls()
        if isinstance(data, MetadataFilter):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("filter harus berupa objek")

        types = data.get("types", data.get("type", ()))
        if isinstance(types, str) and "," in types:
            types = [part for part in types.split(",")]
        type_mode = data.get("type_mode", data.get("typeMode", "any"))
        generations = data.get("generations", ())
        if "generation" in data and data["generation"] is not None:
            generations = (*_as_tuple(generations), data["generation"])
        doc_ids = data.get("doc_ids", data.get("docIds", ()))
        heading = data.get("heading_contains", data.get("heading"))

        return cls(
            types=tuple(str(value) for value in _as_tuple(types)),
            type_mode=str(type_mode).lower(),  # type: ignore[arg-type]
            generations=tuple(int(value) for value in _as_tuple(generations)),
            doc_ids=tuple(str(value) for value in _as_tuple(doc_ids)),
            heading_contains=str(heading) if heading else None,
        )
