"""Typed, versioned execution trace shared by API and offline execution.

Only observed events are populated. ``None`` means a value was not recorded,
while an empty list means the stage ran and observed zero items.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TRACE_VERSION = "v1"

StageStatus = Literal["completed", "skipped", "error", "not_recorded"]


class StageTiming(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duration_ms: float | None = None


class StageEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: StageStatus
    timing: StageTiming = Field(default_factory=StageTiming)
    detail: str | None = None


class CandidateRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    rank: int
    source: str


class SufficiencyAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int
    score: float
    threshold: float
    sufficient: bool


class RetrievalTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str | None = None
    strategy: str | None = None
    dense_search: str | None = None
    filters: dict | None = None
    subqueries: list[str] | None = None
    candidates: list[CandidateRef] | None = None
    fused: list[CandidateRef] | None = None
    reranked: list[CandidateRef] | None = None
    final_evidence: list[CandidateRef] | None = None
    sufficiency: float | None = None
    titles: list[str] | None = None
    attempts: list[SufficiencyAttempt] | None = None
    retried: bool | None = None
    timing: StageTiming = Field(default_factory=StageTiming)


class CitationRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str | None = None
    char_start: int | None = None
    char_end: int | None = None


class ToolCallEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict = Field(default_factory=dict)
    authorized: bool | None = None
    ok: bool | None = None
    elapsed_ms: float | None = None
    error: str | None = None


class VerificationEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool | None = None
    tool_consistent: bool | None = None
    llm_supported: bool | None = None
    reason: str | None = None
    repairs: int | None = None


class AnswerTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generator: str | None = None
    text: str | None = None
    abstained: bool | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    repairs: int | None = None
    verified: bool | None = None


class ExecutionTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_version: str = TRACE_VERSION
    run_id: str | None = None
    query_id: str | None = None
    variant: str
    canonical: bool
    effective_config: dict
    status: Literal["ok", "abstained", "error"] = "ok"
    stages: list[StageEvent] = Field(default_factory=list)
    retrieval: RetrievalTrace | None = None
    answer: AnswerTrace | None = None
    tool_calls: list[ToolCallEvent] | None = None
    authorization: dict | None = None
    temporal: dict | None = None
    verification: VerificationEvent | None = None
    citations: list[CitationRef] | None = None
    usage: dict | None = None
    error: str | None = None

    def stage(self, name: str) -> StageEvent | None:
        return next((event for event in self.stages if event.name == name), None)
