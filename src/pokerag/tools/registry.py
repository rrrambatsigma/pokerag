"""Allowlist, argument validation and execution for B6 tools."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from pokerag.tools.base import ToolError, ToolResult
from pokerag.tools.catalog import DocumentCatalog
from pokerag.tools.documents import document_version
from pokerag.tools.generation import generation_check


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    allowed: frozenset[str]
    required: frozenset[str]
    func: Callable[..., dict]


SPECS: dict[str, ToolSpec] = {
    "document_version": ToolSpec(
        name="document_version",
        description="Return revid, revision timestamp and attribution for a doc_id.",
        allowed=frozenset({"doc_id"}),
        required=frozenset({"doc_id"}),
        func=document_version,
    ),
    "generation_check": ToolSpec(
        name="generation_check",
        description="Return the Pokemon generation from National Dex and check a claim.",
        allowed=frozenset({"doc_id", "entity", "claimed_generation"}),
        required=frozenset(),
        func=generation_check,
    ),
}


def _check_scalar(name: str, value: object) -> None:
    if name == "claimed_generation":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolError("invalid_arguments", "claimed_generation harus integer")
    elif not isinstance(value, str) or not value.strip():
        raise ToolError("invalid_arguments", f"{name} harus string tidak kosong")


class ToolRegistry:
    """Tools enabled for one B6 run; never exposes anything outside the allowlist."""

    def __init__(
        self,
        catalog: DocumentCatalog,
        enabled: Sequence[str],
        *,
        max_output_chars: int = 4000,
        timeout_seconds: float = 2.0,
    ) -> None:
        unknown = [name for name in enabled if name not in SPECS]
        if unknown:
            raise ValueError(f"tool tidak dikenal: {unknown}; pilihan: {sorted(SPECS)}")
        self.catalog = catalog
        self.max_output_chars = max_output_chars
        self.timeout_seconds = timeout_seconds
        self._specs = {name: SPECS[name] for name in enabled}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def schema_sha256(self) -> str:
        payload = {
            name: {"allowed": sorted(spec.allowed), "required": sorted(spec.required)}
            for name, spec in sorted(self._specs.items())
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def authorize(self, name: str, arguments: object) -> ToolSpec:
        spec = self._specs.get(str(name))
        if spec is None:
            raise ToolError(
                "not_authorized",
                f"tool tidak diizinkan untuk B6: {name}; pilihan: {list(self._specs)}",
            )
        if not isinstance(arguments, dict):
            raise ToolError("invalid_arguments", "arguments harus objek")
        unknown = set(arguments) - set(spec.allowed)
        if unknown:
            raise ToolError("invalid_arguments", f"argumen tidak dikenal: {sorted(unknown)}")
        missing = set(spec.required) - set(arguments)
        if missing:
            raise ToolError("invalid_arguments", f"argumen wajib hilang: {sorted(missing)}")
        for key, value in arguments.items():
            _check_scalar(key, value)

        # Validate identifiers before execution. A path-like or unknown doc_id
        # never reaches a tool implementation.
        doc_id = arguments.get("doc_id")
        if doc_id is not None and self.catalog.get(str(doc_id)) is None:
            raise ToolError("unknown_doc", f"doc_id tidak ada di snapshot: {doc_id}")
        entity = arguments.get("entity")
        if entity is not None:
            matches = self.catalog.matches_by_title(str(entity))
            if not matches:
                raise ToolError("unknown_entity", f"entitas tidak ada: {entity}")
            if len(matches) > 1:
                raise ToolError("ambiguous_entity", f"entitas ambigu: {entity}")
        return spec

    def execute(self, name: str, arguments: object) -> ToolResult:
        started = time.perf_counter()
        try:
            spec = self.authorize(name, arguments)
        except ToolError as error:
            return ToolResult(
                tool=str(name),
                ok=False,
                authorized=False,
                error=error.code,
                message=error.message,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            data = spec.func(self.catalog, **arguments)
            rendered = json.dumps(data, ensure_ascii=False, sort_keys=True)
            if len(rendered) > self.max_output_chars:
                raise ToolError(
                    "output_too_large",
                    f"output tool melebihi {self.max_output_chars} karakter",
                )
            elapsed_ms = (time.perf_counter() - started) * 1000
            if elapsed_ms > self.timeout_seconds * 1000:
                raise ToolError(
                    "timeout",
                    f"tool melebihi batas {self.timeout_seconds} detik",
                )
            return ToolResult(
                tool=spec.name,
                ok=True,
                data=data,
                elapsed_ms=elapsed_ms,
            )
        except ToolError as error:
            return ToolResult(
                tool=spec.name,
                ok=False,
                error=error.code,
                message=error.message,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )


def build_registry(
    catalog: DocumentCatalog,
    enabled: Sequence[str],
    *,
    max_output_chars: int = 4000,
    timeout_seconds: float = 2.0,
) -> ToolRegistry:
    return ToolRegistry(
        catalog,
        enabled,
        max_output_chars=max_output_chars,
        timeout_seconds=timeout_seconds,
    )
