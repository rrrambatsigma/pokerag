"""B6 guarded agent loop: one tool call at a time, bounded and traced."""

from __future__ import annotations

import json
from dataclasses import replace
from collections.abc import Callable, Sequence
from typing import Protocol

from pokerag.llm.base import Answer, Completion
from pokerag.llm.qwen import parse_answer
from pokerag.llm.temporal import (
    TemporalCheck,
    claimed_generation_from_question,
    required_tool_for_question,
)
from pokerag.llm.tool_answer import synthesize_tool_answer
from pokerag.llm.tool_parser import (
    TOOL_BUDGET_EXHAUSTED,
    ToolParseError,
    parse_tool_call,
    render_tool_result,
)
from pokerag.retrieval.types import Hit
from pokerag.llm.trace_recorder import call_scope, current_recorder
from pokerag.tools.base import ToolCall, ToolResult
from pokerag.tools.registry import ToolRegistry

ABSTAIN_TEXT = "Not enough evidence in the corpus."


class AgentBase(Protocol):
    """The subset of QwenGenerator the agent needs; fakes implement this too."""

    @property
    def system_text(self) -> str: ...

    def messages(self, question: str, evidence: Sequence[Hit]) -> list[dict[str, str]]: ...

    def complete(
        self, messages: Sequence[dict[str, str]], *, max_new_tokens: int | None = None
    ) -> Completion: ...


def _trace(call: ToolCall, result: ToolResult, trigger: str = "model") -> dict:
    return {
        "tool": call.name,
        "arguments": dict(call.arguments),
        "trigger": trigger,
        "authorized": result.authorized,
        "ok": result.ok,
        "error": result.error,
        "message": result.message,
        "elapsed_ms": round(result.elapsed_ms, 3),
        "data": result.data,
    }


class AgenticGenerator:
    """Answer with evidence, optionally calling the B6 read-only tools.

    The loop is deliberately small: a tool call, its result, then a final answer.
    There is no autonomous multi-step planning. The bound is what makes the
    trace auditable and keeps a small model from looping.
    """

    name = "qwen-b6"

    def __init__(
        self,
        base: AgentBase,
        registry: ToolRegistry,
        *,
        max_calls: int = 2,
        temporal_checker: Callable[[str, Sequence[dict]], TemporalCheck] | None = None,
        auto_temporal_repair: bool = True,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls harus >= 1")
        self._base = base
        self._registry = registry
        self._max_calls = max_calls
        self._temporal_checker = temporal_checker
        self._auto_temporal_repair = auto_temporal_repair

    @property
    def system_text(self) -> str:
        return self._base.system_text

    def complete(
        self, messages: Sequence[dict[str, str]], *, max_new_tokens: int | None = None
    ) -> Completion:
        # VerifyingGenerator uses complete() for its one repair pass.
        return self._base.complete(messages, max_new_tokens=max_new_tokens)

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer:
        messages = list(self._base.messages(question, evidence))
        traces: list[dict] = []
        cited_docs: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        calls = 0
        seen_calls: set[str] = set()
        budget_exhausted = False

        while True:
            kind = "initial_generation" if calls == 0 and not traces else "tool_continuation"
            with call_scope(kind):
                completion = self._base.complete(messages)
            prompt_tokens += completion.prompt_tokens or 0
            completion_tokens += completion.completion_tokens or 0

            try:
                call = parse_tool_call(completion.text)
            except ToolParseError:
                call = None

            recorder = current_recorder()
            if recorder is not None and call is not None:
                recorder.parse(
                    completion.call_id,
                    "tool_call",
                    {"tool": call.name, "arguments": dict(call.arguments)},
                )

            if call is None:
                answer = replace(
                    parse_answer(completion.text, evidence),
                    call_id=completion.call_id,
                )
                if recorder is not None:
                    recorder.parse(
                        completion.call_id,
                        answer.parse_mode,
                        {
                            "answer": answer.text,
                            "citations": list(answer.cited_chunk_ids),
                            "abstain": answer.abstained,
                        },
                    )
                if (
                    self._auto_temporal_repair
                    and self._temporal_checker is not None
                    and evidence
                    and len(traces) < self._max_calls
                ):
                    check = self._temporal_checker(answer.text, traces)
                    required = required_tool_for_question(question)
                    needs_tool = check.status == "unverified" or (
                        check.status == "not_applicable"
                        and required is not None
                        and not traces
                    )
                    if needs_tool:
                        kinds = {claim.kind for claim in check.claims}
                        tool_name = None
                        if kinds.intersection({"revid", "date", "snapshot"}):
                            tool_name = "document_version"
                        elif "generation" in kinds:
                            tool_name = "generation_check"
                        if tool_name is None:
                            tool_name = required
                        if tool_name is not None and tool_name in self._registry.names:
                            arguments = {"doc_id": evidence[0].doc_id}
                            if tool_name == "generation_check":
                                claimed = claimed_generation_from_question(question)
                                if claimed is not None:
                                    arguments["claimed_generation"] = claimed
                            trigger = (
                                "temporal_repair"
                                if check.status == "unverified"
                                else "intent_repair"
                            )
                            result = self._registry.execute(tool_name, arguments)
                            calls += 1
                            entry = _trace(
                                ToolCall(name=tool_name, arguments=arguments),
                                result,
                                trigger=trigger,
                            )
                            traces.append(entry)
                            if current_recorder() is not None:
                                current_recorder().tool(entry)
                            doc_id = (result.data or {}).get("doc_id")
                            if isinstance(doc_id, str):
                                cited_docs.append(doc_id)
                            messages.append(
                                {"role": "assistant", "content": completion.text}
                            )
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        render_tool_result(result)
                                        + "\n\nThe answer made a temporal claim without "
                                        "tool support. Re-answer with this tool result."
                                    ),
                                }
                            )
                            continue

                required = required_tool_for_question(question)
                if required is not None and any(
                    entry.get("tool") == required and entry.get("ok")
                    for entry in traces
                ):
                    synthetic = synthesize_tool_answer(question, traces, evidence)
                    if synthetic is not None:
                        answer = Answer(
                            text=synthetic,
                            cited_chunk_ids=(
                                (evidence[0].chunk_id,) if evidence else ()
                            ),
                            abstained=False,
                            call_id=completion.call_id,
                            parse_mode=answer.parse_mode,
                        )
                return self._final(
                    answer,
                    traces,
                    cited_docs,
                    prompt_tokens,
                    completion_tokens,
                    budget_exhausted=budget_exhausted,
                )

            if calls >= self._max_calls:
                budget_exhausted = True
                messages.append({"role": "assistant", "content": completion.text})
                messages.append({"role": "user", "content": TOOL_BUDGET_EXHAUSTED})
                with call_scope("other"):
                    final = self._base.complete(messages)
                prompt_tokens += final.prompt_tokens or 0
                completion_tokens += final.completion_tokens or 0
                try:
                    retry_call = parse_tool_call(final.text)
                except ToolParseError:
                    retry_call = None
                if retry_call is not None:
                    return Answer(
                        text=ABSTAIN_TEXT,
                        abstained=True,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        raw=final.text,
                        tool_trace=tuple(traces),
                        tool_citations=tuple(dict.fromkeys(cited_docs)),
                        authorization_summary=self._summary(traces, True),
                    )
                answer = replace(
                    parse_answer(final.text, evidence), call_id=final.call_id
                )
                if recorder is not None:
                    recorder.parse(
                        final.call_id,
                        answer.parse_mode,
                        {
                            "answer": answer.text,
                            "citations": list(answer.cited_chunk_ids),
                            "abstain": answer.abstained,
                        },
                    )
                return self._final(
                    answer,
                    traces,
                    cited_docs,
                    prompt_tokens,
                    completion_tokens,
                    budget_exhausted=True,
                )

            signature = json.dumps([call.name, call.arguments], sort_keys=True)
            if signature in seen_calls:
                result = ToolResult(
                    tool=call.name,
                    ok=False,
                    authorized=False,
                    error="duplicate_call",
                    message="tool yang sama dengan argumen yang sama sudah dipanggil",
                )
            else:
                seen_calls.add(signature)
                result = self._registry.execute(call.name, call.arguments)
            calls += 1
            entry = _trace(call, result)
            traces.append(entry)
            if current_recorder() is not None:
                current_recorder().tool(entry)
            doc_id = (result.data or {}).get("doc_id")
            if isinstance(doc_id, str):
                cited_docs.append(doc_id)
            messages.append({"role": "assistant", "content": completion.text})
            messages.append({"role": "user", "content": render_tool_result(result)})

    @staticmethod
    def _summary(traces: list[dict], budget_exhausted: bool) -> dict:
        return {
            "calls": len(traces),
            "allowed": sum(
                1 for trace in traces if trace["authorized"] and trace["ok"]
            ),
            "denied": sum(1 for trace in traces if not trace["authorized"]),
            "failed": sum(
                1 for trace in traces if trace["authorized"] and not trace["ok"]
            ),
            "duplicate": sum(
                1 for trace in traces if trace.get("error") == "duplicate_call"
            ),
            "budget_exhausted": budget_exhausted,
        }

    @classmethod
    def _final(
        cls,
        answer: Answer,
        traces: list[dict],
        cited_docs: list[str],
        prompt_tokens: int,
        completion_tokens: int,
        *,
        budget_exhausted: bool = False,
    ) -> Answer:
        return Answer(
            text=answer.text,
            cited_chunk_ids=answer.cited_chunk_ids,
            abstained=answer.abstained,
            prompt_tokens=prompt_tokens or answer.prompt_tokens,
            completion_tokens=completion_tokens or answer.completion_tokens,
            raw=answer.raw,
            call_id=answer.call_id,
            parse_mode=answer.parse_mode,
            tool_trace=tuple(traces),
            tool_citations=tuple(dict.fromkeys(cited_docs)),
            authorization_summary=cls._summary(traces, budget_exhausted),
        )
