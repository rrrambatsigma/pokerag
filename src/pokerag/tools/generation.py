"""The two read-only B6 tools."""

from __future__ import annotations

from pokerag.tools.base import ToolError
from pokerag.tools.catalog import DocumentCatalog, DocumentRecord


def _record_or_error(catalog: DocumentCatalog, doc_id: str) -> DocumentRecord:
    record = catalog.get(doc_id)
    if record is None:
        raise ToolError("unknown_doc", f"doc_id tidak ada di snapshot: {doc_id}")
    return record


def _resolve_record(
    catalog: DocumentCatalog,
    doc_id: str | None,
    entity: str | None,
) -> DocumentRecord:
    if doc_id is not None and entity is not None:
        by_id = _record_or_error(catalog, str(doc_id).strip())
        matches = catalog.matches_by_title(entity)
        if not matches:
            raise ToolError("unknown_entity", f"entitas tidak ada: {entity}")
        if len(matches) > 1:
            raise ToolError("ambiguous_entity", f"entitas ambigu: {entity}")
        if matches[0].doc_id != by_id.doc_id:
            raise ToolError(
                "invalid_arguments",
                "doc_id dan entity menunjuk dokumen yang berbeda",
            )
        return by_id

    if doc_id is not None:
        return _record_or_error(catalog, str(doc_id).strip())

    if entity is not None:
        matches = catalog.matches_by_title(entity)
        if not matches:
            raise ToolError("unknown_entity", f"entitas tidak ada: {entity}")
        if len(matches) > 1:
            raise ToolError("ambiguous_entity", f"entitas ambigu: {entity}")
        return matches[0]

    raise ToolError("invalid_arguments", "butuh doc_id atau entity")


def generation_check(
    catalog: DocumentCatalog,
    doc_id: str | None = None,
    entity: str | None = None,
    claimed_generation: int | None = None,
) -> dict:
    """Return the generation derived from National Dex, optionally checking a claim."""
    record = _resolve_record(catalog, doc_id, entity)
    if record.generation is None:
        raise ToolError(
            "unknown_generation",
            f"generasi tidak bisa ditentukan untuk {record.doc_id}",
        )

    claimed: int | None = None
    if claimed_generation is not None:
        if isinstance(claimed_generation, bool) or not isinstance(claimed_generation, int):
            raise ToolError("invalid_arguments", "claimed_generation harus integer 1-3")
        if claimed_generation not in (1, 2, 3):
            raise ToolError("invalid_arguments", "claimed_generation harus 1-3")
        claimed = claimed_generation

    return {
        "doc_id": record.doc_id,
        "entity": record.title,
        "dex": record.dex,
        "generation": record.generation,
        "label": f"Generation {['I', 'II', 'III'][record.generation - 1]}",
        "claimed_generation": claimed,
        "matches_claim": None if claimed is None else claimed == record.generation,
        "snapshot": catalog.snapshot,
    }
