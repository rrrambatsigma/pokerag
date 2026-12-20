"""HTTP contract for the chat UI.

Field names are camelCase on purpose: they are copied from
``frontend/src/types.ts`` so the UI can consume the payload without a mapping
layer. ``off`` is a valid mode and means no retrieval (the B0 configuration).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

STRATEGIES = ("fixed", "heading", "hierarchical")
MODES = ("dense", "bm25", "hybrid", "off")


class FilterModel(BaseModel):
    """Optional B3 metadata filter carried by the UI/chat contract."""

    model_config = ConfigDict(extra="forbid")

    types: list[str] = Field(default_factory=list)
    typeMode: Literal["any", "all"] = "any"
    generation: int | None = Field(default=None, ge=1, le=3)
    docIds: list[str] = Field(default_factory=list)
    heading: str | None = None


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6"] = "B4"
    dense: bool = True
    bm25: bool = True
    strategy: Literal["fixed", "heading", "hierarchical"] = "heading"
    topK: int = Field(default=5, ge=1, le=50)
    filter: FilterModel | None = None


class Citation(BaseModel):
    n: int
    chunkId: str
    docId: str
    title: str
    dex: int | None = None
    types: list[str] = Field(default_factory=list)
    headingPath: list[str] = Field(default_factory=list)
    excerpt: str
    url: str
    score: float


class ChatMessage(BaseModel):
    id: str
    role: Literal["assistant"] = "assistant"
    text: str
    createdAt: int
    citations: list[Citation] = Field(default_factory=list)
    toolCalls: list[dict] = Field(default_factory=list)
    authorization: dict | None = None
    temporal: dict | None = None
    verification: dict | None = None
    retrieval: dict | None = None
    settings: SettingsModel
    pending: bool = False
    variant: str | None = None
    sufficiency: float | None = None
    retried: bool | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    settings: SettingsModel = Field(default_factory=SettingsModel)
    include_trace: bool = False


class ChatResponse(BaseModel):
    message: ChatMessage
    trace: dict | None = None


class ChunkDetail(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    char_start: int
    char_end: int
    url: str = ""


class ChunkResponse(BaseModel):
    snapshot: str
    strategy: str
    index_version: str
    items: list[ChunkDetail] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    mode: str
    strategy: str
    citations: list[Citation] = Field(default_factory=list)
    filters: dict | None = None


class HealthResponse(BaseModel):
    status: str
    snapshot: str
    index_version: str
    strategy: str
    collection: str
    generator: str
    variant: str
    modes: list[str]
    tools: list[str] = Field(default_factory=list)
    temporal: bool = False
    filter: bool = True
    sufficiency: bool = False
    retry: bool = False
    pinned: bool = False
    engine: bool = False
    selectable_variants: list[str] = Field(default_factory=list)
    adapter_paths: dict = Field(default_factory=dict)
    adapters_available: dict = Field(default_factory=dict)
    adapters_loaded: list[str] = Field(default_factory=list)
    effective: dict | None = None
    qdrant: str = "embedded"
    dense_search: str = "exact"


def mode_for(settings: SettingsModel) -> str:
    """Map the UI toggles to one retrieval mode."""
    if settings.dense and settings.bm25:
        return "hybrid"
    if settings.dense:
        return "dense"
    if settings.bm25:
        return "bm25"
    return "off"
