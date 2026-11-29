"""Deterministic temporal checks for B6 answers.

The corpus has one pinned revision per document, so "temporal" means consistency
with that snapshot: a claimed revid/date/generation must be supported by a tool
result. The check never calls a model; it is a second layer under the LLM
verifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

TemporalStatus = Literal["not_applicable", "match", "mismatch", "unverified"]

REVID = re.compile(
    r"\b(?:revid|revision|rev)\s*(?:#|:)?\s*(\d{4,})\b", re.IGNORECASE
)
DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})(?:T[0-9:.]+Z?)?\b")
MONTH_DATE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s+(20\d{2})\b",
    re.IGNORECASE,
)
DAY_MONTH = re.compile(
    r"\b(\d{1,2})\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(20\d{2})\b",
    re.IGNORECASE,
)
GENERATION = re.compile(
    r"\b(?:generation|generasi|gen)\s*(I{1,3}|IV|V|1|2|3)\b", re.IGNORECASE
)
SNAPSHOT = re.compile(
    r"\b(?:snapshot|snap)\b\s*(?:id|name)?\s*[:#]?\s*([A-Za-z0-9._-]+)",
    re.IGNORECASE,
)
VERSION_INTENT = re.compile(
    r"\b(?:revid|revision|rev|version|snapshot|updated|revised)\b", re.IGNORECASE
)
GENERATION_INTENT = re.compile(r"\b(?:generation|generasi|gen)\b", re.IGNORECASE)

ROMAN = {"i": 1, "ii": 2, "iii": 3}
MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


@dataclass(frozen=True)
class TemporalClaim:
    kind: Literal["revid", "date", "generation", "snapshot"]
    value: str
    text: str


@dataclass(frozen=True)
class TemporalCheck:
    status: TemporalStatus
    claims: tuple[TemporalClaim, ...] = ()
    checked_against: tuple[str, ...] = ()
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "claims": [
                {"kind": claim.kind, "value": claim.value, "text": claim.text}
                for claim in self.claims
            ],
            "checked_against": list(self.checked_against),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VerificationReport:
    supported: bool
    temporal: TemporalCheck
    tool_consistent: bool
    llm_supported: bool
    reason: str

    def as_dict(self) -> dict:
        return {
            "supported": self.supported,
            "temporal": self.temporal.as_dict(),
            "tool_consistent": self.tool_consistent,
            "llm_supported": self.llm_supported,
            "reason": self.reason,
        }


def _generation_value(raw: str) -> int | None:
    lowered = raw.strip().lower()
    if lowered in ROMAN:
        return ROMAN[lowered]
    try:
        value = int(lowered)
    except ValueError:
        return None
    return value if 1 <= value <= 3 else None


def required_tool_for_question(question: str) -> str | None:
    """Tool implied by an explicit version/snapshot/generation question."""
    if VERSION_INTENT.search(question):
        return "document_version"
    if GENERATION_INTENT.search(question):
        return "generation_check"
    return None


def claimed_generation_from_question(question: str) -> int | None:
    match = GENERATION.search(question)
    if not match:
        return None
    return _generation_value(match.group(1))


def extract_claims(text: str) -> tuple[TemporalClaim, ...]:
    """Extract only explicit revision, date and generation claims."""
    claims: list[TemporalClaim] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, value: str, match: re.Match) -> None:
        key = (kind, value)
        if key not in seen:
            seen.add(key)
            claims.append(TemporalClaim(kind=kind, value=value, text=match.group(0)))

    for match in REVID.finditer(text):
        add("revid", match.group(1), match)
    for match in DATE.finditer(text):
        add("date", match.group(1), match)
    for match in MONTH_DATE.finditer(text):
        month = MONTHS[match.group(1).lower()]
        add("date", f"{match.group(3)}-{month:02d}-{int(match.group(2)):02d}", match)
    for match in DAY_MONTH.finditer(text):
        month = MONTHS[match.group(2).lower()]
        add("date", f"{match.group(3)}-{month:02d}-{int(match.group(1)):02d}", match)
    for match in GENERATION.finditer(text):
        value = _generation_value(match.group(1))
        if value is not None:
            add("generation", str(value), match)
    for match in SNAPSHOT.finditer(text):
        add("snapshot", match.group(1).rstrip(".,;:"), match)
    return tuple(claims)


def _tool_data(tool_trace: Sequence[dict], name: str) -> list[dict]:
    return [
        entry["data"]
        for entry in tool_trace
        if entry.get("tool") == name
        and entry.get("ok")
        and isinstance(entry.get("data"), dict)
    ]


def check_temporal(text: str, tool_trace: Sequence[dict]) -> TemporalCheck:
    claims = extract_claims(text)
    if not claims:
        return TemporalCheck("not_applicable", reason="tidak ada klaim temporal eksplisit")

    versions = _tool_data(tool_trace, "document_version")
    generations = _tool_data(tool_trace, "generation_check")
    checked: list[str] = []
    mismatches: list[str] = []
    unverified: list[str] = []

    revids = {str(data.get("revid")) for data in versions if data.get("revid") is not None}
    dates = {
        str(data.get("rev_timestamp", ""))[:10]
        for data in versions
        if data.get("rev_timestamp")
    }
    generation_values = {
        str(data.get("generation"))
        for data in generations
        if data.get("generation") is not None
    }
    snapshot_values = {
        str(data.get("snapshot"))
        for data in versions
        if data.get("snapshot")
    }

    for claim in claims:
        if claim.kind == "revid":
            if not revids:
                unverified.append(f"revid {claim.value} tanpa document_version")
            elif claim.value in revids:
                checked.append("document_version.revid")
            else:
                mismatches.append(
                    f"revid {claim.value} != {sorted(revids)}"
                )
        elif claim.kind == "date":
            if not dates:
                unverified.append(f"tanggal {claim.value} tanpa document_version")
            elif claim.value in dates:
                checked.append("document_version.rev_timestamp")
            else:
                mismatches.append(
                    f"tanggal {claim.value} != {sorted(dates)}"
                )
        elif claim.kind == "generation":
            if not generation_values:
                unverified.append(f"generation {claim.value} tanpa generation_check")
            elif claim.value in generation_values:
                checked.append("generation_check.generation")
            else:
                mismatches.append(
                    f"generation {claim.value} != {sorted(generation_values)}"
                )
        else:
            if not snapshot_values:
                unverified.append(f"snapshot {claim.value} tanpa document_version")
            elif claim.value in snapshot_values:
                checked.append("document_version.snapshot")
            else:
                mismatches.append(
                    f"snapshot {claim.value} != {sorted(snapshot_values)}"
                )

    checked_against = tuple(dict.fromkeys(checked))
    if mismatches:
        return TemporalCheck(
            "mismatch",
            claims,
            checked_against,
            "; ".join(mismatches),
        )
    if unverified:
        return TemporalCheck(
            "unverified",
            claims,
            checked_against,
            "; ".join(unverified),
        )
    return TemporalCheck(
        "match",
        claims,
        checked_against,
        "semua klaim temporal cocok dengan tool result",
    )


def tool_consistency(tool_trace: Sequence[dict], *, abstained: bool) -> tuple[bool, str]:
    """Reject a confident answer whose only tool attempts were unauthorized."""
    denied = [entry for entry in tool_trace if entry.get("authorized") is False]
    if not denied:
        return True, "tidak ada tool call yang ditolak"
    if abstained:
        return True, "tool ditolak dan jawaban abstain"
    names = sorted({str(entry.get("tool")) for entry in denied})
    return False, f"tool ditolak tetapi jawaban tetap diberikan: {names}"
