"""Shared types for B6 tools and authorization results."""

from __future__ import annotations

from dataclasses import dataclass, field


class ToolError(Exception):
    """A tool failure with a stable code for traces and tests."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    data: dict | None = None
    error: str | None = None
    message: str | None = None
    authorized: bool = True
    elapsed_ms: float = 0.0

    def as_dict(self) -> dict:
        payload: dict = {
            "tool": self.tool,
            "ok": self.ok,
            "authorized": self.authorized,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }
        if self.data is not None:
            payload["data"] = self.data
        if self.error is not None:
            payload["error"] = self.error
        if self.message is not None:
            payload["message"] = self.message
        return payload
