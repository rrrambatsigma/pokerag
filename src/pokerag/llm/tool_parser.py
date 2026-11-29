"""Parse the B6 tool-call contract out of model text.

The model is asked for exactly one JSON object. Small models sometimes wrap it
in prose or a code fence, so extraction is tolerant; the tool name and argument
shape are not.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from pokerag.tools.base import ToolCall, ToolResult

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class ToolParseError(ValueError):
    """The object looked like a tool call but violates the contract."""


def _payload(text: str) -> dict | None:
    fenced = FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_tool_call(text: str) -> ToolCall | None:
    payload = _payload(text)
    if payload is None or "tool" not in payload:
        return None
    if "answer" in payload:
        raise ToolParseError("objek tidak boleh memuat tool dan answer sekaligus")

    name = payload.get("tool")
    if not isinstance(name, str) or not name.strip():
        raise ToolParseError("tool harus string tidak kosong")

    arguments = payload.get("arguments", payload.get("args", {}))
    if not isinstance(arguments, Mapping):
        raise ToolParseError("arguments harus objek")
    return ToolCall(name=name.strip(), arguments=dict(arguments))


def render_tool_result(result: ToolResult) -> str:
    return "TOOL RESULT\n" + json.dumps(result.as_dict(), ensure_ascii=False, sort_keys=True)


def render_tool_trace(traces: Sequence[dict]) -> str:
    if not traces:
        return ""
    return "TOOL RESULTS\n" + json.dumps(list(traces), ensure_ascii=False, sort_keys=True)


TOOL_BUDGET_EXHAUSTED = (
    "TOOL BUDGET EXHAUSTED. Do not call another tool. "
    "Answer from the evidence and tool results already provided, or abstain."
)
