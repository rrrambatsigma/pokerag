"""Typed, versioned execution trace shared by API and offline execution.

Only observed events are populated. ``None`` means a value was not recorded,
while an empty list means the stage ran and observed zero items.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TRACE_VERSION = "v2"

StageStatus = Literal["running", "completed", "skipped", "error", "not_recorded"]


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


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seq: int
    event_id: str
    parent_id: str | None = None
    name: str
    status: StageStatus
    timing: StageTiming = Field(default_factory=StageTiming)
    detail: str | None = None


class CandidateTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    rank: int
    contributions: dict[str, float] | None = None


class SourceTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested: int
    actual: int
    hits: list[CandidateTrace] = Field(default_factory=list)


class FilterTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kept: int
    removed: int
    removed_ids: list[str] = Field(default_factory=list)
    post_filter_ranks: list[CandidateTrace] = Field(default_factory=list)


class SubqueryTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subquery_id: str
    text: str
    dense: SourceTrace | None = None
    bm25: SourceTrace | None = None
    dense_filter: FilterTrace | None = None
    bm25_filter: FilterTrace | None = None
    fused_full: list[CandidateTrace] | None = None
    fused_selected: list[CandidateTrace] | None = None
    timing: StageTiming = Field(default_factory=StageTiming)


class RerankTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    device: str | None = None
    dtype: str | None = None
    input: list[CandidateTrace] = Field(default_factory=list)
    scores: list[CandidateTrace] = Field(default_factory=list)
    sorted_full: list[CandidateTrace] = Field(default_factory=list)
    selected: list[CandidateTrace] = Field(default_factory=list)
    timing: StageTiming = Field(default_factory=StageTiming)


class RetrievalAttemptTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_id: str
    attempt: int
    reason: Literal["initial", "retry"]
    requested_candidates: int
    subqueries: list[SubqueryTrace] = Field(default_factory=list)
    dedup_kept: int = 0
    dedup_dropped: int = 0
    dedup_dropped_ids: list[str] = Field(default_factory=list)
    rerank: RerankTrace | None = None
    sufficiency: float | None = None
    titles: list[str] | None = None
    threshold: float | None = None
    retry_triggered: bool | None = None
    retry_new_candidates: list[str] | None = None
    final_evidence: list[CandidateTrace] = Field(default_factory=list)
    timing: StageTiming = Field(default_factory=StageTiming)


class ModelCallTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    parent_id: str | None = None
    kind: Literal[
        "initial_generation",
        "tool_continuation",
        "verification",
        "repair",
        "other",
    ]
    model_id: str | None = None
    revision: str | None = None
    tokenizer: str | None = None
    provider_metadata: dict | None = None
    messages: list[dict]
    sampling: dict | None = None
    max_new_tokens: int | None = None
    adapter_available: bool | None = None
    adapter_requested: bool | None = None
    adapter_active: bool | None = None
    raw_output: str | None = None
    parse_mode: str | None = None
    parsed: dict | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    timing: StageTiming = Field(default_factory=StageTiming)
    truncated: bool = False
    original_chars: int | None = None
    stored_chars: int | None = None


class VerificationAttemptTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_id: str
    parent_id: str | None = None
    attempt: int
    model_call_id: str | None = None
    candidate_answer: str | None = None
    candidate_call_id: str | None = None
    raw_verdict: str | None = None
    parse_mode: str | None = None
    verdict: dict | None = None
    temporal: dict | None = None
    tool_consistent: bool | None = None
    decision: str | None = None
    repair_index: int | None = None


class CitationsDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieved: list[CitationRef] = Field(default_factory=list)
    model: list[CitationRef] = Field(default_factory=list)
    display_fallback: list[CitationRef] = Field(default_factory=list)


class ResourceTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cuda_allocated_mb: float | None = None
    cuda_reserved_mb: float | None = None
    cuda_peak_allocated_mb: float | None = None
    cuda_device_total_mb: float | None = None
    not_recorded: list[str] = Field(default_factory=list)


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
    trigger: str | None = None
    authorized: bool | None = None
    ok: bool | None = None
    elapsed_ms: float | None = None
    error: str | None = None
    data: dict | None = None
    message: str | None = None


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
    trace_id: str
    complete: bool = True
    instrumentation_errors: list[str] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)
    planner: dict | None = None
    attempts: list[RetrievalAttemptTrace] = Field(default_factory=list)
    generation_calls: list[ModelCallTrace] = Field(default_factory=list)
    verification_attempts: list[VerificationAttemptTrace] = Field(default_factory=list)
    citations_detail: CitationsDetail | None = None
    resources: ResourceTrace | None = None
    resource_samples: list[dict] = Field(default_factory=list)
    boundary_timing: dict | None = None
    run_timing: dict | None = None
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
