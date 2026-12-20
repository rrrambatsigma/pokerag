"""The ``document_version`` B6 tool."""

from __future__ import annotations

from pokerag.tools.base import ToolError
from pokerag.tools.catalog import DocumentCatalog, DocumentRecord


def _record_or_error(catalog: DocumentCatalog, doc_id: str) -> DocumentRecord:
    record = catalog.get(doc_id)
    if record is None:
        raise ToolError("unknown_doc", f"doc_id tidak ada di snapshot: {doc_id}")
    return record


def document_version(catalog: DocumentCatalog, doc_id: str) -> dict:
    """Return the immutable revision metadata for one document."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ToolError("invalid_arguments", "doc_id harus string tidak kosong")
    record = _record_or_error(catalog, doc_id.strip())
    return {
        "doc_id": record.doc_id,
        "title": record.title,
        "revid": record.revid,
        "rev_timestamp": record.rev_timestamp,
        "snapshot": catalog.snapshot,
        "url": record.url,
        "license_name": record.license_name,
        "attribution": record.attribution,
    }
