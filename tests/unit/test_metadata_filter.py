"""Metadata filter semantics for B3, with no index and no network."""

from __future__ import annotations

import pytest

from pokerag.retrieval.document_meta import DocMeta
from pokerag.retrieval.filters import MetadataFilter, generation_for_dex


def meta(
    doc_id: str = "d1",
    dex: int | None = 6,
    types: tuple[str, ...] = ("fire", "flying"),
) -> DocMeta:
    return DocMeta(
        doc_id=doc_id,
        title="Charizard",
        dex=dex,
        types=types,
        url=f"https://example.invalid/{doc_id}",
    )


def test_generation_boundaries() -> None:
    assert generation_for_dex(1) == 1
    assert generation_for_dex(151) == 1
    assert generation_for_dex(152) == 2
    assert generation_for_dex(251) == 2
    assert generation_for_dex(252) == 3
    assert generation_for_dex(386) == 3
    assert generation_for_dex(387) is None
    assert generation_for_dex(None) is None


def test_type_filter_any_matches_either_type() -> None:
    filters = MetadataFilter(types=("fire",))
    assert filters.matches("d1", meta(), ["Biology"])
    assert not filters.matches("d1", meta(types=("water",)), ["Biology"])


def test_type_filter_all_requires_every_type() -> None:
    filters = MetadataFilter(types=("fire", "flying"), type_mode="all")
    assert filters.matches("d1", meta(), ["Biology"])
    assert not filters.matches("d1", meta(types=("fire",)), ["Biology"])


def test_generation_filter_uses_dex() -> None:
    filters = MetadataFilter(generations=(1,))
    assert filters.matches("d1", meta(dex=6), ["Biology"])
    assert not filters.matches("d1", meta(dex=152), ["Biology"])


def test_doc_id_filter_does_not_need_metadata() -> None:
    filters = MetadataFilter(doc_ids=("d1",))
    assert filters.matches("d1", None, [])
    assert not filters.matches("d2", None, [])


def test_heading_filter_is_case_insensitive() -> None:
    filters = MetadataFilter(heading_contains="biology")
    assert filters.matches("d1", meta(), ["Biology", "Abilities"])
    assert not filters.matches("d1", meta(), ["Game data"])


def test_empty_filter_is_a_no_op() -> None:
    filters = MetadataFilter()
    assert filters.is_empty
    assert filters.matches("d1", None, [])


def test_invalid_type_and_generation_are_rejected() -> None:
    with pytest.raises(ValueError, match="tipe"):
        MetadataFilter(types=("sound",))
    with pytest.raises(ValueError, match="generasi"):
        MetadataFilter(generations=(4,))


def test_from_dict_accepts_aliases_and_single_values() -> None:
    filters = MetadataFilter.from_dict(
        {
            "type": "fire",
            "generation": 1,
            "docIds": ["d1"],
            "heading": "Biology",
        }
    )

    assert filters.types == ("fire",)
    assert filters.generations == (1,)
    assert filters.doc_ids == ("d1",)
    assert filters.heading_contains == "Biology"


def test_as_dict_round_trips() -> None:
    filters = MetadataFilter(
        types=("fire",), generations=(1,), doc_ids=("d1",), heading_contains="Biology"
    )
    assert MetadataFilter.from_dict(filters.as_dict()) == filters
