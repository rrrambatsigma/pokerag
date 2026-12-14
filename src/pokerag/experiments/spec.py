"""Declarative experiment specifications and deterministic matrix expansion."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

Stage = Literal["smoke", "dev", "pilot", "final"]
Kind = Literal["generation", "retrieval", "tool"]
ConditionStatus = Literal["active", "provisional", "blocked"]


class DatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    queries: str
    qrels: str
    pool_qrels: str | None = None
    lock: str | None = None
    split: str = "test_locked"
    dataset: str = "core"


class ConditionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    variant: str
    overrides: dict[str, Any] = Field(default_factory=dict)
    adapter_seed: int | None = None
    status: ConditionStatus = "active"
    reason: str = ""
    protocol: str = "standard_generation_v1"

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not value.strip() or "/" in value or " " in value:
            raise ValueError("condition id harus sederhana dan unik")
        return value


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    kind: Kind
    stage: Stage = "dev"
    dataset: DatasetSpec
    conditions: list[ConditionSpec]
    fixed: dict[str, Any] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=lambda: [7, 17, 27])
    trace: Literal["off", "on"] = "off"
    trace_queries: list[str] = Field(default_factory=list)
    limit: int | None = None
    output_root: str = "artifacts/experiments"
    notes: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not value.strip() or "/" in value or " " in value:
            raise ValueError("experiment id harus sederhana")
        return value

    @field_validator("conditions")
    @classmethod
    def _conditions(cls, value: list[ConditionSpec]) -> list[ConditionSpec]:
        ids = [item.id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("condition id duplikat")
        if not value:
            raise ValueError("experiment tanpa condition")
        return value

    @field_validator("trace_queries")
    @classmethod
    def _trace_queries(cls, value: list[str]) -> list[str]:
        if value:
            raise ValueError("selected-query tracing belum didukung; gunakan trace: on")
        return value

    @field_validator("seeds")
    @classmethod
    def _seeds(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("seeds kosong")
        if len(value) != len(set(value)):
            raise ValueError("seeds duplikat")
        return value


class RunPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_id: str
    condition_id: str
    variant: str
    seed: int | None
    overrides: dict[str, Any]
    adapter_seed: int | None = None
    protocol: str
    trace_enabled: bool
    trace_queries: list[str]
    limit: int | None
    status: ConditionStatus
    reason: str = ""

    @property
    def key(self) -> str:
        return f"{self.condition_id}-s{self.seed}" if self.seed is not None else self.condition_id


def load_spec(path: str | Path, *, root: str | Path | None = None) -> ExperimentSpec:
    path = Path(path)
    root = Path(root).resolve() if root is not None else Path.cwd().resolve()
    if not path.is_absolute():
        path = root / path
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: spec harus mapping")
    spec = ExperimentSpec.model_validate(payload)
    spec.dataset.queries = str(_resolve(root, spec.dataset.queries))
    spec.dataset.qrels = str(_resolve(root, spec.dataset.qrels))
    if spec.dataset.pool_qrels:
        spec.dataset.pool_qrels = str(_resolve(root, spec.dataset.pool_qrels))
    if spec.dataset.lock:
        spec.dataset.lock = str(_resolve(root, spec.dataset.lock))
    return spec


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def expand(spec: ExperimentSpec) -> list[RunPlan]:
    """Expand conditions deterministically, with retrieval seed not fabricated."""
    matrix: list[RunPlan] = []
    for condition in spec.conditions:
        merged = {**spec.fixed, **condition.overrides}
        seeds: list[int | None] = spec.seeds if spec.kind in ("generation", "tool") else [None]
        for seed in seeds:
            trace_enabled = spec.trace == "on" or (
                spec.trace == "selected" and bool(spec.trace_queries)
            )
            matrix.append(
                RunPlan(
                    experiment_id=spec.id,
                    condition_id=condition.id,
                    variant=condition.variant,
                    seed=seed,
                    overrides=merged,
                    adapter_seed=condition.adapter_seed,
                    protocol=condition.protocol,
                    trace_enabled=trace_enabled,
                    trace_queries=list(spec.trace_queries),
                    limit=spec.limit,
                    status=condition.status,
                    reason=condition.reason,
                )
            )
    return matrix


def estimated_calls(spec: ExperimentSpec, matrix: list[RunPlan] | None = None) -> int:
    matrix = matrix or expand(spec)
    count = 0
    path = Path(spec.dataset.queries)
    if path.is_file() and path.suffix.lower() == ".jsonl":
        count = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    elif path.is_file() and path.suffix.lower() == ".csv":
        count = max(0, sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) - 1)
    if spec.limit is not None:
        count = min(count, spec.limit)
    return count * len(matrix)


def spec_payload(spec: ExperimentSpec) -> dict:
    payload = spec.model_dump()
    payload["queries_resolved"] = spec.dataset.queries
    payload["qrels_resolved"] = spec.dataset.qrels
    return payload
