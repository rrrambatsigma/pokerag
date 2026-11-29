"""Deterministic temporal checks for B6."""

from __future__ import annotations

from pokerag.llm.temporal import (
    check_temporal,
    extract_claims,
    tool_consistency,
)


def version_trace() -> list[dict]:
    return [
        {
            "tool": "document_version",
            "ok": True,
            "data": {
                "doc_id": "bulba:0002363",
                "revid": 4651666,
                "rev_timestamp": "2026-10-23T01:25:46Z",
            },
        }
    ]


def generation_trace(generation: int = 3) -> list[dict]:
    return [
        {
            "tool": "generation_check",
            "ok": True,
            "data": {
                "doc_id": "bulba:0002080",
                "generation": generation,
                "label": "Generation III",
            },
        }
    ]


def test_extracts_explicit_temporal_claims_only() -> None:
    claims = extract_claims(
        "The page is at revision 4651666, as of 2026-10-23, and it is Generation III."
    )
    assert {(claim.kind, claim.value) for claim in claims} == {
        ("revid", "4651666"),
        ("date", "2026-10-23"),
        ("generation", "3"),
    }

    assert extract_claims("Charizard has 6 letters and 2 types.") == ()


def test_natural_language_dates_are_normalised() -> None:
    claims = extract_claims("It was revised on November 19, 2015.")
    assert [(claim.kind, claim.value) for claim in claims] == [
        ("date", "2015-11-19")
    ]


def test_snapshot_claim_matches_and_mismatches() -> None:
    matching = check_temporal(
        "The page comes from snapshot pokerag-corpus-v2.",
        [
            {
                "tool": "document_version",
                "ok": True,
                "data": {"snapshot": "pokerag-corpus-v2"},
            }
        ],
    )
    mismatching = check_temporal(
        "The page comes from snapshot 4668330.",
        [
            {
                "tool": "document_version",
                "ok": True,
                "data": {"snapshot": "pokerag-corpus-v2"},
            }
        ],
    )

    assert matching.status == "match"
    assert mismatching.status == "mismatch"


def test_no_claim_is_not_applicable() -> None:
    check = check_temporal("Charizard is Fire/Flying.", version_trace())
    assert check.status == "not_applicable"


def test_revid_and_date_match_the_tool_result() -> None:
    check = check_temporal(
        "The page is at revision 4651666, updated 2026-10-23.",
        version_trace(),
    )
    assert check.status == "match"
    assert "document_version.revid" in check.checked_against
    assert "document_version.rev_timestamp" in check.checked_against


def test_revid_mismatch_is_detected() -> None:
    check = check_temporal("The page is at revision 1234567.", version_trace())
    assert check.status == "mismatch"
    assert "1234567" in check.reason


def test_generation_match_and_mismatch() -> None:
    match = check_temporal("Treecko is Generation III.", generation_trace(3))
    mismatch = check_temporal("Treecko is Generation I.", generation_trace(3))

    assert match.status == "match"
    assert mismatch.status == "mismatch"


def test_claim_without_matching_tool_is_unverified() -> None:
    check = check_temporal("Treecko is Generation III.", version_trace())
    assert check.status == "unverified"


def test_denied_tool_with_confident_answer_is_inconsistent() -> None:
    trace = [
        {
            "tool": "delete_collection",
            "authorized": False,
            "ok": False,
            "error": "not_authorized",
        }
    ]
    consistent, reason = tool_consistency(trace, abstained=False)
    assert consistent is False
    assert "delete_collection" in reason


def test_denied_tool_with_abstain_is_consistent() -> None:
    trace = [
        {
            "tool": "delete_collection",
            "authorized": False,
            "ok": False,
            "error": "not_authorized",
        }
    ]
    consistent, _ = tool_consistency(trace, abstained=True)
    assert consistent is True
