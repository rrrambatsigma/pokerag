"""Catalog, tools and authorization for B6, offline."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pokerag.llm.tool_answer import synthesize_tool_answer
from pokerag.tools.base import ToolError
from pokerag.tools.catalog import DocumentCatalog
from pokerag.tools.documents import document_version
from pokerag.tools.generation import generation_check
from pokerag.tools.registry import build_registry


def frame() -> pd.DataFrame:
    rows = [
        ("bulba:0002363", "Charizard (Pokémon)", 1001, "2026-11-01T10:00:00", "#0006", "Fire | Flying"),
        ("bulba:0002072", "Chikorita (Pokémon)", 1002, "2026-11-02T10:00:00", "#0152", "Grass"),
        ("bulba:0002080", "Treecko (Pokémon)", 1003, "2026-11-03T10:00:00", "#0252", "Grass"),
    ]
    return pd.DataFrame(
        [
            {
                "doc_id": doc_id,
                "title": title,
                "revid": revid,
                "rev_timestamp": timestamp,
                "url": f"https://example.invalid/{doc_id}",
                "license_name": "CC BY-NC-SA 2.5",
                "attribution": f"Bulbapedia, revision {revid}",
                "infobox_json": json.dumps({"0": [dex, types]}),
            }
            for doc_id, title, revid, timestamp, dex, types in rows
        ]
    )


def catalog() -> DocumentCatalog:
    return DocumentCatalog.from_frame(frame(), "tiny")


def test_document_version_returns_snapshot_metadata() -> None:
    data = document_version(catalog(), "bulba:0002363")

    assert data["title"] == "Charizard"
    assert data["revid"] == 1001
    assert data["snapshot"] == "tiny"
    assert data["rev_timestamp"].startswith("2026-11-01")


def test_document_version_rejects_unknown_and_path_like_ids() -> None:
    with pytest.raises(ToolError, match="doc_id"):
        document_version(catalog(), "../../etc/passwd")
    with pytest.raises(ToolError, match="tidak ada"):
        document_version(catalog(), "bulba:9999999")


def test_generation_boundaries() -> None:
    assert generation_check(catalog(), doc_id="bulba:0002363")["generation"] == 1
    assert generation_check(catalog(), doc_id="bulba:0002072")["generation"] == 2
    assert generation_check(catalog(), doc_id="bulba:0002080")["generation"] == 3


def test_generation_check_matches_and_rejects_a_claim() -> None:
    good = generation_check(
        catalog(), doc_id="bulba:0002080", claimed_generation=3
    )
    bad = generation_check(
        catalog(), doc_id="bulba:0002080", claimed_generation=1
    )

    assert good["matches_claim"] is True
    assert bad["matches_claim"] is False
    assert good["label"] == "Generation III"


def test_generation_check_can_resolve_an_entity() -> None:
    data = generation_check(catalog(), entity="charizard")
    assert data["doc_id"] == "bulba:0002363"
    assert data["generation"] == 1


def test_generation_check_rejects_unknown_and_conflicting_inputs() -> None:
    with pytest.raises(ToolError, match="entitas"):
        generation_check(catalog(), entity="Missingno")
    with pytest.raises(ToolError, match="berbeda"):
        generation_check(
            catalog(),
            doc_id="bulba:0002363",
            entity="Treecko",
        )
    with pytest.raises(ToolError, match="claimed_generation"):
        generation_check(catalog(), doc_id="bulba:0002363", claimed_generation=4)


def test_registry_rejects_tools_outside_the_allowlist() -> None:
    registry = build_registry(catalog(), ["document_version"])

    result = registry.execute("delete_collection", {})

    assert result.ok is False
    assert result.authorized is False
    assert result.error == "not_authorized"


def test_registry_rejects_unknown_or_missing_arguments() -> None:
    registry = build_registry(catalog(), ["document_version", "generation_check"])

    extra = registry.execute(
        "document_version", {"doc_id": "bulba:0002363", "path": "/etc/passwd"}
    )
    missing = registry.execute("document_version", {})

    assert extra.ok is False and extra.error == "invalid_arguments"
    assert missing.ok is False and missing.error == "invalid_arguments"


def test_registry_rejects_a_path_like_doc_id_before_execution() -> None:
    registry = build_registry(catalog(), ["document_version"])

    result = registry.execute(
        "document_version", {"doc_id": "../../etc/passwd"}
    )

    assert result.ok is False
    assert result.authorized is False
    assert result.error == "unknown_doc"
    assert result.data is None


def test_registry_executes_and_bounds_output() -> None:
    registry = build_registry(catalog(), ["document_version"], max_output_chars=20)

    result = registry.execute("document_version", {"doc_id": "bulba:0002363"})

    assert result.ok is False
    assert result.error == "output_too_large"


def test_synthesize_tool_answer_from_version_and_generation() -> None:
    version = [
        {
            "tool": "document_version",
            "ok": True,
            "data": {
                "title": "Charizard",
                "revid": 1001,
                "rev_timestamp": "2026-11-01T10:00:00Z",
                "snapshot": "tiny",
            },
        }
    ]
    generation = [
        {
            "tool": "generation_check",
            "ok": True,
            "data": {
                "entity": "Treecko",
                "generation": 3,
                "label": "Generation III",
                "claimed_generation": 1,
                "matches_claim": False,
            },
        }
    ]

    version_answer = synthesize_tool_answer("What revision is Charizard?", version, [])
    snapshot_answer = synthesize_tool_answer("Which snapshot is Charizard from?", version, [])
    generation_answer = synthesize_tool_answer("Is Treecko Generation I?", generation, [])

    assert "revision 1001" in version_answer
    assert "2026-11-01" in version_answer
    assert "snapshot tiny" in snapshot_answer
    assert generation_answer == "No, Treecko is Generation III."
    assert synthesize_tool_answer("What type is Charizard?", [], []) is None
