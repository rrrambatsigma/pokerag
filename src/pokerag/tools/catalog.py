"""Read-only document catalog for B6 tools.

The catalog is loaded once from the frozen ``documents.parquet``. Tools must
never accept arbitrary paths or SQL; a ``doc_id`` is valid only if it exists in
this catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pokerag.retrieval.document_meta import display_title, parse_infobox
from pokerag.retrieval.filters import generation_for_dex


def _timestamp(value: object) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def normalise_title(value: str) -> str:
    """Case-fold and collapse whitespace; no substring matching."""
    return " ".join(str(value).casefold().split())


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    title: str
    revid: int
    rev_timestamp: str
    url: str
    license_name: str
    attribution: str
    dex: int | None
    types: tuple[str, ...]
    generation: int | None


class DocumentCatalog:
    """Immutable view over the documents in one snapshot."""

    def __init__(self, records: dict[str, DocumentRecord], snapshot: str) -> None:
        self._records = dict(records)
        self.snapshot = snapshot
        by_title: dict[str, list[DocumentRecord]] = {}
        for record in self._records.values():
            by_title.setdefault(normalise_title(record.title), []).append(record)
        self._by_title = by_title

    def __len__(self) -> int:
        return len(self._records)

    def get(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(str(doc_id))

    def all_doc_ids(self) -> frozenset[str]:
        return frozenset(self._records)

    def matches_by_title(self, title: str) -> list[DocumentRecord]:
        return list(self._by_title.get(normalise_title(title), ()))

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, snapshot: str) -> "DocumentCatalog":
        records: dict[str, DocumentRecord] = {}
        for row in frame.itertuples(index=False):
            dex, types = parse_infobox(getattr(row, "infobox_json", None))
            doc_id = str(row.doc_id)
            records[doc_id] = DocumentRecord(
                doc_id=doc_id,
                title=display_title(str(row.title)),
                revid=int(getattr(row, "revid", 0) or 0),
                rev_timestamp=_timestamp(getattr(row, "rev_timestamp", "")),
                url=str(getattr(row, "url", "") or ""),
                license_name=str(getattr(row, "license_name", "") or ""),
                attribution=str(getattr(row, "attribution", "") or ""),
                dex=dex,
                types=types,
                generation=generation_for_dex(dex),
            )
        return cls(records, snapshot)


def load_document_catalog(index_cfg) -> DocumentCatalog:
    """Load the catalog from the snapshot's ``documents.parquet``."""
    path: Path = index_cfg.snapshot_dir / "documents.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing documents.parquet: {path}")
    frame = pd.read_parquet(
        path,
        columns=[
            "doc_id",
            "title",
            "revid",
            "rev_timestamp",
            "url",
            "license_name",
            "attribution",
            "infobox_json",
        ],
    )
    return DocumentCatalog.from_frame(frame, index_cfg.snapshot)
