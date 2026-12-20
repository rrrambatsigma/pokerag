"""Adaptive retrieval utility: assess coverage, retry once with a wider pool.

Diagnostic tool only. The official runner, ``VariantEngine`` and pinned API
variants use ``pokerag.llm.sufficiency`` + retry per ADR-0025.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from pokerag.retrieval.sufficiency import Sufficiency, assess
from pokerag.retrieval.types import Hit

Search = Callable[..., Sequence[Hit]]
Rerank = Callable[[str, Sequence[Hit], int], Sequence[Hit]]


@dataclass(frozen=True)
class AdaptiveResult:
    hits: list[Hit]
    sufficiency: Sufficiency
    attempts: int
    retry_triggered: bool
    trace: dict

    def as_dict(self) -> dict:
        return {
            "attempts": self.attempts,
            "retry_triggered": self.retry_triggered,
            **self.trace,
        }


def _collect(
    *,
    question: str,
    subqueries: Sequence[str],
    search: Search,
    rerank: Rerank | None,
    candidate_k: int,
    top_k: int,
    filters=None,
) -> list[Hit]:
    seen: set[str] = set()
    candidates: list[Hit] = []
    for subquery in subqueries:
        kwargs = {"filters": filters} if filters is not None else {}
        for hit in search(subquery, top_k=candidate_k, **kwargs):
            if hit.chunk_id not in seen:
                seen.add(hit.chunk_id)
                candidates.append(hit)
    if rerank is not None:
        return list(rerank(question, candidates, top_k))
    return candidates[:top_k]


def retrieve_adaptive(
    *,
    question: str,
    subqueries: Sequence[str],
    search: Search,
    rerank: Rerank | None,
    top_k: int,
    candidate_k: int,
    threshold: float = 0.6,
    max_retries: int = 1,
    filters=None,
) -> AdaptiveResult:
    """Retrieve, assess sufficiency, and retry at most ``max_retries`` times."""
    if max_retries < 0:
        raise ValueError("max_retries tidak boleh negatif")
    if threshold < 0 or threshold > 1:
        raise ValueError("threshold harus 0..1")

    attempts = 0
    retry_triggered = False
    attempts_trace: list[dict] = []

    hits = _collect(
        question=question,
        subqueries=subqueries,
        search=search,
        rerank=rerank,
        candidate_k=candidate_k,
        top_k=top_k,
        filters=filters,
    )
    sufficiency = assess(question, hits, threshold=threshold)
    attempts_trace.append(
        {"attempt": attempts + 1, **sufficiency.as_dict(), "hits": len(hits)}
    )

    while not sufficiency.sufficient and attempts < max_retries:
        attempts += 1
        retry_triggered = True
        expanded = list(dict.fromkeys([*subqueries, question]))
        retry_top_k = max(top_k, min(top_k * 2, 10))
        retry_candidates = max(candidate_k, retry_top_k * 4)
        hits = _collect(
            question=question,
            subqueries=expanded,
            search=search,
            rerank=rerank,
            candidate_k=retry_candidates,
            top_k=retry_top_k,
            filters=filters,
        )
        sufficiency = assess(question, hits, threshold=threshold)
        attempts_trace.append(
            {"attempt": attempts + 1, **sufficiency.as_dict(), "hits": len(hits)}
        )

    return AdaptiveResult(
        hits=list(hits),
        sufficiency=sufficiency,
        attempts=attempts,
        retry_triggered=retry_triggered,
        trace={
            "threshold": threshold,
            "max_retries": max_retries,
            "sufficiency": attempts_trace,
        },
    )
