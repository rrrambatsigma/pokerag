"""Render a verified answer from structured tool data.

A 1.5B model can call a tool and still paraphrase the wrong number. For B6's
structured metadata questions, the safe final answer is rendered directly from
the successful tool result; the LLM verifier still runs on it, and the temporal
checker still checks it. This is deliberately narrow: non-tool questions keep
the normal generated answer.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pokerag.retrieval.types import Hit


def _latest(traces: Sequence[dict], name: str) -> dict | None:
    for entry in reversed(traces):
        if entry.get("tool") == name and entry.get("ok") and isinstance(entry.get("data"), dict):
            return entry["data"]
    return None


def _wants_snapshot(question: str) -> bool:
    return bool(re.search(r"\bsnapshot\b", question, re.IGNORECASE))


def synthesize_tool_answer(
    question: str,
    traces: Sequence[dict],
    evidence: Sequence[Hit],
) -> str | None:
    """Return a deterministic answer for a structured tool question."""
    generation = _latest(traces, "generation_check")
    if generation is not None:
        entity = str(generation.get("entity") or "The Pokemon")
        label = str(generation.get("label") or "the recorded generation")
        claimed = generation.get("claimed_generation")
        matches = generation.get("matches_claim")
        if claimed is not None and matches is True:
            return f"Yes, {entity} is {label}."
        if claimed is not None and matches is False:
            return f"No, {entity} is {label}."
        return f"{entity} is {label}."

    version = _latest(traces, "document_version")
    if version is None:
        return None
    title = str(version.get("title") or "The page")
    if _wants_snapshot(question):
        snapshot = version.get("snapshot")
        if snapshot:
            return f"The {title} page comes from snapshot {snapshot}."
    revid = version.get("revid")
    timestamp = str(version.get("rev_timestamp") or "")[:10]
    if revid is not None and timestamp:
        return (
            f"The {title} page is at revision {revid}, "
            f"last revised {timestamp} (snapshot {version.get('snapshot', 'unknown')})."
        )
    return None
