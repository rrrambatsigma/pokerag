"""Request-scoped trace recorder shared by API and offline execution."""

from __future__ import annotations

import contextvars
import os
import time
import uuid
from contextlib import contextmanager

from pokerag.llm.trace import (
    AnswerTrace,
    ToolCallEvent,
    CandidateTrace,
    CitationsDetail,
    ExecutionTrace,
    ModelCallTrace,
    ResourceTrace,
    RetrievalAttemptTrace,
    RerankTrace,
    StageEvent,
    StageTiming,
    TraceEvent,
    VerificationAttemptTrace,
)

_CURRENT: contextvars.ContextVar["TraceRecorder | None"] = contextvars.ContextVar(
    "pokerag_trace_recorder", default=None
)
_KIND: contextvars.ContextVar[str] = contextvars.ContextVar("pokerag_trace_kind", default="other")
_PARENT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "pokerag_trace_parent", default=None
)

MAX_RAW_CHARS = int(os.environ.get("POKERAG_TRACE_MAX_CHARS", "0")) or None
_SUMMARY_STAGES: set[str] = set()


def current_recorder() -> "TraceRecorder | None":
    return _CURRENT.get()


def current_kind() -> str:
    return _KIND.get()


def current_parent() -> str | None:
    return _PARENT.get()


@contextmanager
def trace_scope(recorder: "TraceRecorder | None"):
    token = _CURRENT.set(recorder)
    try:
        yield recorder
    finally:
        _CURRENT.reset(token)


@contextmanager
def parent_scope(parent_id: str | None):
    token = _PARENT.set(parent_id)
    try:
        yield
    finally:
        _PARENT.reset(token)


@contextmanager
def call_scope(kind: str, parent_id: str | None = None):
    kind_token = _KIND.set(kind)
    parent_token = _PARENT.set(
        parent_id if parent_id is not None else _PARENT.get()
    )
    try:
        yield
    finally:
        _KIND.reset(kind_token)
        _PARENT.reset(parent_token)


def _bound(value: str | None) -> tuple[str | None, bool, int | None]:
    if value is None:
        return None, False, None
    original = len(value)
    if MAX_RAW_CHARS is not None and original > MAX_RAW_CHARS:
        return value[:MAX_RAW_CHARS], True, original
    return value, False, original


class TraceRecorder:
    def __init__(
        self,
        *,
        variant: str,
        canonical: bool,
        effective_config: dict,
        run_id: str | None = None,
        query_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self.trace = ExecutionTrace(
            trace_id=trace_id or uuid.uuid4().hex,
            run_id=run_id,
            query_id=query_id,
            variant=variant,
            canonical=canonical,
            effective_config=effective_config,
        )
        self._started = time.perf_counter()
        self._seq = 0
        self._open: dict[str, tuple[float, TraceEvent]] = {}
        self._active_ms = 0.0
        self._retrieval_ms = 0.0
        self._generation_ms = 0.0
        self._wall_start = time.perf_counter()

    def begin(
        self,
        name: str,
        *,
        parent_id: str | None = None,
        detail: str | None = None,
        event_id: str | None = None,
    ) -> str:
        event = TraceEvent(
            seq=self._seq,
            event_id=event_id or uuid.uuid4().hex,
            parent_id=parent_id,
            name=name,
            status="running",
            detail=detail,
        )
        self._seq += 1
        self.trace.events.append(event)
        self._open[event.event_id] = (time.perf_counter(), event)
        return event.event_id

    def end(
        self,
        event_id: str,
        *,
        status: str = "completed",
        detail: str | None = None,
    ) -> None:
        entry = self._open.pop(event_id, None)
        if entry is None:
            return
        started, event = entry
        event.status = status  # type: ignore[assignment]
        event.timing = StageTiming(
            duration_ms=round((time.perf_counter() - started) * 1000, 3)
        )
        if detail is not None:
            event.detail = detail
        if event.name in _SUMMARY_STAGES:
            self.trace.stages.append(
                StageEvent(
                    name=event.name,
                    status=event.status,
                    timing=event.timing,
                    detail=event.detail,
                )
            )

    def event(
        self,
        name: str,
        *,
        parent_id: str | None = None,
        status: str = "completed",
        detail: str | None = None,
        event_id: str | None = None,
    ) -> str:
        event_id = self.begin(
            name, parent_id=parent_id, detail=detail, event_id=event_id
        )
        self.end(event_id, status=status, detail=detail)
        return event_id

    def add_active(self, *, retrieval_ms: float = 0.0, generation_ms: float = 0.0) -> None:
        self._retrieval_ms += retrieval_ms
        self._generation_ms += generation_ms
        self._active_ms += retrieval_ms + generation_ms

    def instrumentation_error(self, sanitized: str) -> None:
        self.trace.complete = False
        message = sanitized.strip().splitlines()[0][:200] if sanitized else "instrumentation error"
        if message not in self.trace.instrumentation_errors:
            self.trace.instrumentation_errors.append(message)

    def model_call(
        self,
        *,
        kind: str,
        messages: list[dict],
        raw_output: str,
        model_id: str | None,
        revision: str | None,
        tokenizer: str | None,
        sampling: dict | None,
        max_new_tokens: int | None,
        adapter_available: bool,
        adapter_requested: bool,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        duration_ms: float,
        parent_id: str | None = None,
        call_id: str | None = None,
        provider_metadata: dict | None = None,
    ) -> str:
        call_id = call_id or uuid.uuid4().hex
        stored, truncated, original = _bound(raw_output)
        self.event(
            "model_call",
            parent_id=parent_id,
            status="completed",
            detail=f"{kind}:{call_id}",
            event_id=call_id,
        )
        for event in self.trace.events:
            if event.event_id == call_id:
                event.timing = StageTiming(duration_ms=round(duration_ms, 3))
                break
        self.trace.generation_calls.append(
            ModelCallTrace(
                call_id=call_id,
                parent_id=parent_id,
                kind=kind,  # type: ignore[arg-type]
                model_id=model_id,
                revision=revision,
                tokenizer=tokenizer,
                provider_metadata=provider_metadata,
                messages=list(messages),
                sampling=sampling,
                max_new_tokens=max_new_tokens,
                adapter_available=adapter_available,
                adapter_requested=adapter_requested,
                adapter_active=adapter_available and adapter_requested,
                raw_output=stored,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                timing=StageTiming(duration_ms=round(duration_ms, 3)),
                truncated=truncated,
                original_chars=original,
                stored_chars=len(stored) if stored is not None else None,
            )
        )
        return call_id

    def parse(self, call_id: str | None, parse_mode: str | None, parsed: dict | None) -> None:
        if call_id is None:
            return
        for call in self.trace.generation_calls:
            if call.call_id == call_id:
                call.parse_mode = parse_mode
                call.parsed = parsed
                return

    def retrieval_attempt(self, attempt: RetrievalAttemptTrace) -> None:
        self.trace.attempts.append(attempt)

    def rerank(self, attempt_index: int, trace: RerankTrace) -> None:
        if self.trace.attempts and len(self.trace.attempts) > attempt_index:
            self.trace.attempts[attempt_index].rerank = trace

    def tool(self, item: dict) -> None:
        event = ToolCallEvent(
            tool=str(item.get("tool")),
            arguments=dict(item.get("arguments") or {}),
            trigger=item.get("trigger"),
            authorized=item.get("authorized"),
            ok=item.get("ok"),
            elapsed_ms=item.get("elapsed_ms"),
            error=item.get("error"),
            data=item.get("data"),
            message=item.get("message"),
        )
        self.trace.tool_calls = list(self.trace.tool_calls or []) + [event]
        parent = current_parent()
        self.event(
            "tool_call",
            parent_id=parent,
            detail=f"{event.tool}:{event.trigger}",
        )

    def verification(self, attempt: VerificationAttemptTrace) -> None:
        self.trace.verification_attempts.append(attempt)
        self.event(
            "verification",
            parent_id=attempt.model_call_id,
            detail=attempt.decision,
        )

    def sample_resources(self, label: str = "sample", scope: str = "process") -> None:
        resource = ResourceTrace()
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                resource.cuda_allocated_mb = round(torch.cuda.memory_allocated() / 1e6, 3)
                resource.cuda_reserved_mb = round(torch.cuda.memory_reserved() / 1e6, 3)
                resource.cuda_peak_allocated_mb = round(
                    torch.cuda.max_memory_allocated() / 1e6, 3
                )
                resource.cuda_device_total_mb = round((total) / 1e6, 3)
            else:
                resource.not_recorded.extend(
                    ["cuda_allocated", "cuda_reserved", "cuda_peak", "cuda_device_total"]
                )
        except Exception:
            resource.not_recorded.extend(
                ["cuda_allocated", "cuda_reserved", "cuda_peak", "cuda_device_total"]
            )
        self.trace.resources = resource
        self.trace.resource_samples.append(
            {"label": label, "scope": scope, **resource.model_dump()}
        )

    def finish(
        self,
        *,
        answer,
        retrieved,
        model_citations,
        display_fallback=(),
        status: str = "ok",
    ) -> ExecutionTrace:
        self.trace.answer = AnswerTrace(
            generator=None,
            text=answer.text,
            abstained=answer.abstained,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            repairs=answer.repairs,
            verified=answer.verified,
        )
        self.trace.citations_detail = CitationsDetail(
            retrieved=list(retrieved),
            model=list(model_citations),
            display_fallback=list(display_fallback),
        )
        self.trace.citations = list(model_citations)
        self.trace.authorization = answer.authorization_summary
        self.trace.temporal = answer.temporal
        self.trace.status = status  # type: ignore[assignment]
        total = self._active_ms
        if total <= 0 and self.trace.retrieval is not None:
            total = float(self.trace.retrieval.timing.duration_ms or 0.0)
        self.trace.run_timing = {
            "retrieval_ms": round(self._retrieval_ms, 3),
            "generation_ms": round(self._generation_ms, 3),
            "active_ms": round(total, 3),
            "elapsed_wall_ms": round(
                (time.perf_counter() - self._wall_start) * 1000, 3
            ),
        }
        return self.trace


def _guarded(method):
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:  # noqa: BLE001 - instrumentation must not break inference
            try:
                self.instrumentation_error(
                    f"{method.__name__} instrumentation failed: {type(error).__name__}"
                )
            except Exception:
                pass
            return None

    return wrapper


for _name in (
    "event",
    "begin",
    "end",
    "model_call",
    "parse",
    "retrieval_attempt",
    "rerank",
    "tool",
    "verification",
    "sample_resources",
    "finish",
):
    setattr(TraceRecorder, _name, _guarded(getattr(TraceRecorder, _name)))
