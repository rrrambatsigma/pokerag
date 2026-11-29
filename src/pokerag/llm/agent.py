"""B6 guarded agent loop: one tool call at a time, bounded and traced."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pokerag.llm.base import Answer, Completion
from pokerag.llm.qwen import parse_answer
from pokerag.llm.tool_parser import (
    TOOL_BUDGET_EXHAUSTED,
    ToolParseError,
    parse_tool_call,
    render_tool_result,
)
from pokerag.retrieval.types import Hit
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


def _trace(call: ToolCall, result: ToolResult) -> dict:
    return {
        "tool": call.name,
        "arguments": dict(call.arguments),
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
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls harus >= 1")
        self._base = base
        self._registry = registry
        self._max_calls = max_calls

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

        while True:
            completion = self._base.complete(messages)
            prompt_tokens += completion.prompt_tokens or 0
            completion_tokens += completion.completion_tokens or 0

            try:
                call = parse_tool_call(completion.text)
            except ToolParseError:
                call = None

            if call is None:
                answer = parse_answer(completion.text, evidence)
                return self._final(
                    answer,
                    traces,
                    cited_docs,
                    prompt_tokens,
                    completion_tokens,
                )

            if calls >= self._max_calls:
                messages.append({"role": "assistant", "content": completion.text})
                messages.append({"role": "user", "content": TOOL_BUDGET_EXHAUSTED})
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
                    )
                answer = parse_answer(final.text, evidence)
                return self._final(
                    answer,
                    traces,
                    cited_docs,
                    prompt_tokens,
                    completion_tokens,
                )

            calls += 1
            result = self._registry.execute(call.name, call.arguments)
            traces.append(_trace(call, result))
            doc_id = (result.data or {}).get("doc_id")
            if isinstance(doc_id, str):
                cited_docs.append(doc_id)
            messages.append({"role": "assistant", "content": completion.text})
            messages.append({"role": "user", "content": render_tool_result(result)})

    @staticmethod
    def _final(
        answer: Answer,
        traces: list[dict],
        cited_docs: list[str],
        prompt_tokens: int,
        completion_tokens: int,
    ) -> Answer:
        return Answer(
            text=answer.text,
            cited_chunk_ids=answer.cited_chunk_ids,
            abstained=answer.abstained,
            prompt_tokens=prompt_tokens or answer.prompt_tokens,
            completion_tokens=completion_tokens or answer.completion_tokens,
            raw=answer.raw,
            tool_trace=tuple(traces),
            tool_citations=tuple(dict.fromkeys(cited_docs)),
        )
