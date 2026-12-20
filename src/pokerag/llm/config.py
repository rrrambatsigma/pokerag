"""Typed configuration for the B0-B6 ladder."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

EXPECTED = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")
MODES = ("off", "dense", "bm25", "hybrid")
STRATEGIES = ("fixed", "heading", "hierarchical")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(Strict):
    model_id: str
    revision: str | None = None
    dtype: str = "float16"
    device: str = "cuda"


class SamplingRef(Strict):
    temperature: float
    top_p: float
    max_new_tokens: int
    seeds: list[int] = Field(min_length=1)


class RerankerRef(Strict):
    model_id: str
    revision: str | None = None
    dtype: str = "float16"
    device: str = "cuda"
    candidates: int = 20


class SufficiencyRef(Strict):
    threshold: float = 0.6
    retry_factor: int = 2


class RemoteVerifierRef(Strict):
    """Explicit, metered research verifier; generator remains the pinned base."""
    provider: Literal["opencode-console-metered"] = "opencode-console-metered"
    endpoint: Literal["https://opencode.ai/inference/openai/v1/chat/completions"] = "https://opencode.ai/inference/openai/v1/chat/completions"
    model_id: Literal["deepseek-v4.1-flash"] = "deepseek-v4.1-flash"
    revision: None = None  # Provider does not expose a pinned revision.
    temperature: float = Field(default=0.2, ge=0)
    top_p: float = Field(default=0.9, gt=0, le=1)
    max_new_tokens: int = Field(default=2048, gt=0, le=2048)
    timeout_seconds: float = Field(default=120, gt=0, le=120)


class VerifierRef(Strict):
    system_prompt: str
    user_prompt: str
    repair_user_prompt: str
    max_repairs: int = 1
    remote: RemoteVerifierRef | None = None


class RetrievalRef(Strict):
    mode: Literal["off", "dense", "bm25", "hybrid"]
    strategy: Literal["fixed", "heading", "hierarchical"]
    top_k: int


class AdapterRef(Strict):
    enabled: bool = False
    path: str | None = None
    reason: str | None = None


class ToolPolicy(Strict):
    max_calls: int = 2
    timeout_seconds: float = 2.0
    max_output_chars: int = 4000


class Variant(Strict):
    system_prompt: str
    user_prompt: str
    fewshot: str | None = None
    retrieval: RetrievalRef
    reranker: bool = False
    planner: bool = False
    sufficiency: bool = False
    verifier: bool = False
    adapter: AdapterRef = Field(default_factory=AdapterRef)
    tools: list[str] = Field(default_factory=list)
    notes: str | None = None


class Ladder(Strict):
    base_model: ModelRef
    sampling: SamplingRef
    reranker: RerankerRef | None = None
    verifier: VerifierRef | None = None
    sufficiency: SufficiencyRef | None = None
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)
    configs: dict[str, Variant]

    def require_pinned(self) -> None:
        """Runs may only start once every model revision is pinned."""
        if not self.base_model.revision:
            raise ValueError(
                "base_model.revision belum di-pin; isi commit sha model sebelum run"
            )
        uses_reranker = any(variant.reranker for variant in self.configs.values())
        if uses_reranker:
            if self.reranker is None:
                raise ValueError("config memakai reranker tetapi blok reranker tidak ada")
            if not self.reranker.revision:
                raise ValueError("reranker.revision belum di-pin")


def _prompt_text(root: Path, relative: str, problems: list[str]) -> str:
    path = root / relative
    if not path.is_file():
        problems.append(f"prompt tidak ada: {relative}")
        return ""
    return path.read_text(encoding="utf-8")


def _validate_variant(name: str, variant: Variant, root: Path, problems: list[str]) -> None:
    system = _prompt_text(root, variant.system_prompt, problems)
    user = _prompt_text(root, variant.user_prompt, problems)
    if variant.fewshot:
        _prompt_text(root, variant.fewshot, problems)

    if not system:
        problems.append(f"{name}: system prompt kosong")
    if "{question}" not in user:
        problems.append(f"{name}: user prompt tidak memuat {{question}}")
    if variant.retrieval.mode != "off" and "{evidence}" not in user:
        problems.append(f"{name}: retrieval aktif tetapi user prompt tidak memuat {{evidence}}")
    if name in ("B0", "B1") and variant.retrieval.mode != "off":
        problems.append(f"{name}: retrieval harus off")
    if variant.retrieval.mode == "off" and name not in ("B0", "B1"):
        problems.append(f"{name}: retrieval off hanya sah untuk B0/B1")
    if name == "B2" and variant.retrieval.mode != "dense":
        problems.append("B2: mode harus dense")
    if variant.retrieval.mode == "dense" and name != "B2":
        problems.append(f"{name}: mode dense hanya untuk B2")
    if name in ("B3", "B4", "B5", "B6") and variant.retrieval.mode != "hybrid":
        problems.append(f"{name}: mode harus hybrid")
    if name == "B2" and variant.reranker:
        problems.append("B2: reranker belum boleh aktif")
    if name in ("B3", "B4", "B5", "B6") and not variant.reranker:
        problems.append(f"{name}: reranker harus aktif")
    if name in ("B4", "B5", "B6"):
        for flag in ("planner", "sufficiency", "verifier"):
            if not getattr(variant, flag):
                problems.append(f"{name}: {flag} harus aktif")
    if name == "B5" and not variant.adapter.enabled and not variant.adapter.reason:
        problems.append("B5: adapter nonaktif harus punya alasan")
    if name == "B5" and variant.adapter.enabled and not variant.adapter.path:
        problems.append("B5: adapter aktif harus punya path")
    if name == "B6" and not variant.tools:
        problems.append("B6: tools tidak boleh kosong")


def load_ladder(path: str | Path) -> Ladder:
    """Load and validate the ladder. Prompt paths resolve from the repo root."""
    ladder_path = Path(path)
    data = yaml.safe_load(ladder_path.read_text(encoding="utf-8"))
    ladder = Ladder.model_validate(data)

    problems: list[str] = []
    root = ladder_path.resolve().parent.parent
    if tuple(ladder.configs) != EXPECTED:
        problems.append(
            f"configs harus berurutan {EXPECTED}, ditemukan {tuple(ladder.configs)}"
        )
    if len(ladder.sampling.seeds) < 3:
        problems.append("sampling.seeds minimal tiga untuk tiga run independen")
    uses_reranker = any(variant.reranker for variant in ladder.configs.values())
    if uses_reranker and ladder.reranker is None:
        problems.append("config memakai reranker tetapi blok reranker tidak ada")
    if uses_reranker and ladder.reranker is not None:
        for name, variant in ladder.configs.items():
            if variant.reranker and ladder.reranker.candidates < variant.retrieval.top_k:
                problems.append(
                    f"{name}: reranker.candidates lebih kecil dari top_k"
                )

    uses_sufficiency = any(variant.sufficiency for variant in ladder.configs.values())
    if uses_sufficiency:
        if ladder.sufficiency is None:
            problems.append("config memakai sufficiency tetapi blok sufficiency tidak ada")
        else:
            if not 0 < ladder.sufficiency.threshold < 1:
                problems.append("sufficiency.threshold harus di antara 0 dan 1")
            if ladder.sufficiency.retry_factor < 2:
                problems.append("sufficiency.retry_factor minimal 2")

    uses_verifier = any(variant.verifier for variant in ladder.configs.values())
    if uses_verifier:
        if ladder.verifier is None:
            problems.append("config memakai verifier tetapi blok verifier tidak ada")
        else:
            for relative in (
                ladder.verifier.system_prompt,
                ladder.verifier.user_prompt,
                ladder.verifier.repair_user_prompt,
            ):
                if not (root / relative).is_file():
                    problems.append(f"prompt verifier tidak ada: {relative}")
            if ladder.verifier.max_repairs < 0:
                problems.append("verifier.max_repairs tidak boleh negatif")

    if ladder.tool_policy.max_calls < 1:
        problems.append("tool_policy.max_calls harus >= 1")
    if ladder.tool_policy.timeout_seconds <= 0:
        problems.append("tool_policy.timeout_seconds harus > 0")
    if ladder.tool_policy.max_output_chars < 1:
        problems.append("tool_policy.max_output_chars harus >= 1")

    for name in EXPECTED:
        variant = ladder.configs.get(name)
        if variant is None:
            problems.append(f"config {name} tidak ada")
            continue
        _validate_variant(name, variant, root, problems)

    if problems:
        raise ValueError("ladder tidak valid:\n- " + "\n- ".join(problems))
    return ladder
