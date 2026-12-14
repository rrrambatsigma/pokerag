"""Build gold qrels from blind annotator exports.

The annotation tool stores one row per quoted span. A multi-hop query therefore
produces several rows, and an unanswerable query produces one row with no
document. This module groups those rows into one gold record per query, so the
evaluator can score multi-document evidence and keep the unanswerable slice.

Three policies are available because there is no adjudication yet:

* ``single`` uses one annotator, the honest default while people disagree.
* ``union`` keeps every span any annotator marked.
* ``intersection`` keeps only spans every annotator marked, which is the
  conservative lower bound. A query whose intersection is empty is reported as
  skipped, not silently turned into an unanswerable one.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from pokerag.core.jsonl import read_jsonl, write_jsonl
from pokerag.retrieval.filters import MetadataFilter

POLICIES = ("single", "union", "intersection")


@dataclass(frozen=True)
class QueryMeta:
    query_id: str
    text: str
    slice: str = ""
    note: str = ""
    filters: MetadataFilter | None = None


@dataclass(frozen=True)
class ExportRow:
    query_id: str
    annotator: str
    doc_id: str | None
    start: int | None
    end: int | None
    answerable: bool
    quote: str = ""
    slice: str = ""
    level: int = 1
    role: str = "annotator"
    revid: int | None = None
    query_text: str = ""
    chunk_id: str | None = None


@dataclass(frozen=True)
class GoldSpan:
    start: int
    end: int
    quote: str = ""
    level: int = 1


@dataclass(frozen=True)
class GoldDoc:
    doc_id: str
    spans: tuple[GoldSpan, ...]


@dataclass(frozen=True)
class GoldQuery:
    query_id: str
    query: str
    slice: str
    answerable: bool
    gold: tuple[GoldDoc, ...]
    annotators: tuple[str, ...]
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "slice": self.slice,
            "note": self.note,
            "answerable": self.answerable,
            "annotators": list(self.annotators),
            "gold": [
                {
                    "doc_id": doc.doc_id,
                    "spans": [[span.start, span.end] for span in doc.spans],
                    "quotes": [span.quote for span in doc.spans],
                    "levels": [span.level for span in doc.spans],
                }
                for doc in self.gold
            ],
        }


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _rows_from_path(path: Path) -> Iterable[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing export: {path}")
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)
        return
    yield from read_jsonl(path)


def read_export(path: Path, annotator: str | None = None) -> list[ExportRow]:
    """Read one annotator export (JSONL or CSV) into typed rows."""
    rows: list[ExportRow] = []
    for raw in _rows_from_path(path):
        status = str(raw.get("status") or "done").strip().lower()
        if status and status != "done":
            continue
        query_id = str(raw.get("query_id") or "").strip()
        if not query_id:
            continue
        name = str(raw.get("annotator") or annotator or "").strip()
        if not name:
            raise ValueError(f"{path}: baris tanpa annotator dan --annotator tidak diisi")

        doc_id = raw.get("doc_id")
        doc_id = str(doc_id).strip() if doc_id not in (None, "") else None
        start = raw.get("char_start")
        end = raw.get("char_end")
        if doc_id is not None:
            if start in (None, "") or end in (None, ""):
                raise ValueError(f"{path}: {query_id} punya doc_id tanpa offset")
            start = int(start)
            end = int(end)
            if end <= start:
                raise ValueError(f"{path}: {query_id} punya span tidak valid {start}-{end}")
        else:
            start = end = None

        raw_level = raw.get("relevance_level")
        if raw_level in (None, ""):
            raw_level = raw.get("relevance")
        if raw_level in (None, ""):
            level = 1 if doc_id is not None else 0
        else:
            level = int(raw_level)
        if level not in (0, 1, 2):
            raise ValueError(f"{path}: {query_id} punya relevance_level tidak valid: {level}")

        if "answerable" in raw:
            answerable = _truthy(raw["answerable"])
        else:
            answerable = level >= 1 and doc_id is not None

        role = str(raw.get("role") or raw.get("evidence_role") or "").strip()
        if not role:
            curator = doc_id is not None and (
                name == "curator"
                or _truthy(raw.get("curator_addendum", False))
            )
            role = "addendum" if curator else "annotator"
        if role not in ("annotator", "addendum"):
            raise ValueError(f"{path}: {query_id} punya role tidak valid: {role}")

        rows.append(
            ExportRow(
                query_id=query_id,
                annotator=name,
                doc_id=doc_id,
                start=start,
                end=end,
                answerable=answerable,
                quote=str(raw.get("quote") or raw.get("curator_quote") or ""),
                slice=str(raw.get("slice") or ""),
                level=level,
                role=role,
                revid=int(raw["revid"]) if raw.get("revid") not in (None, "") else None,
                query_text=str(raw.get("query_text") or ""),
                chunk_id=str(raw["chunk_id"]) if raw.get("chunk_id") not in (None, "") else None,
            )
        )
    return rows


def load_queries(path: Path) -> dict[str, QueryMeta]:
    """Read query text and slice from the annotator query set (CSV or JSON)."""
    if not path.is_file():
        raise FileNotFoundError(f"missing query set: {path}")
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    elif path.suffix.lower() == ".jsonl":
        raw_rows = list(read_jsonl(path))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "queries" in payload:
            payload = payload["queries"]
        raw_rows = list(payload)

    queries: dict[str, QueryMeta] = {}
    for raw in raw_rows:
        query_id = str(raw.get("query_id") or raw.get("id") or "").strip()
        text = str(raw.get("text") or raw.get("query") or "").strip()
        if not query_id or not text:
            raise ValueError(f"{path}: baris tanpa query_id atau text")
        if query_id in queries:
            raise ValueError(f"{path}: query_id duplikat {query_id}")
        filters_data = raw.get("filter")
        if isinstance(filters_data, str):
            filters_data = json.loads(filters_data) if filters_data.strip() else None
        try:
            filters = MetadataFilter.from_dict(filters_data) if filters_data else None
        except ValueError as error:
            raise ValueError(f"{path}: filter tidak valid di {query_id}: {error}") from error
        queries[query_id] = QueryMeta(
            query_id=query_id,
            text=text,
            slice=str(raw.get("slice") or ""),
            note=str(raw.get("note") or ""),
            filters=filters,
        )
    if not queries:
        raise ValueError(f"{path}: query set kosong")
    return queries


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((start, end) for start, end in intervals if end > start)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersect_groups(groups: Sequence[Sequence[tuple[int, int]]]) -> list[tuple[int, int]]:
    """Ranges covered by at least one interval from every group."""
    if not groups:
        return []
    current = merge_intervals(groups[0])
    for group in groups[1:]:
        candidates: list[tuple[int, int]] = []
        for left in current:
            for right in merge_intervals(group):
                start = max(left[0], right[0])
                end = min(left[1], right[1])
                if start < end:
                    candidates.append((start, end))
        current = merge_intervals(candidates)
        if not current:
            return []
    return current


def _query_slice(per_annotator: dict[str, list[ExportRow]], names: Sequence[str]) -> str:
    for name in names:
        for row in per_annotator[name]:
            if row.slice:
                return row.slice
    return ""


def _spans_for(rows: Sequence[ExportRow]) -> list[GoldSpan]:
    best: dict[tuple[int, int], GoldSpan] = {}
    for row in rows:
        if row.doc_id is None or row.start is None or row.end is None:
            continue
        if row.level < 1:
            continue
        key = (row.start, row.end)
        current = best.get(key)
        if current is None or row.level > current.level:
            best[key] = GoldSpan(row.start, row.end, row.quote, row.level)
    return sorted(best.values(), key=lambda span: (span.start, span.end))


def _docs_by_annotator(rows: Sequence[ExportRow]) -> dict[str, dict[str, list[ExportRow]]]:
    grouped: dict[str, dict[str, list[ExportRow]]] = {}
    for row in rows:
        if row.doc_id is None or row.level < 1:
            continue
        grouped.setdefault(row.annotator, {}).setdefault(row.doc_id, []).append(row)
    return grouped


def build_gold(
    exports: dict[str, Sequence[ExportRow]],
    queries: dict[str, QueryMeta],
    *,
    policy: str = "single",
    annotator: str | None = None,
) -> list[GoldQuery]:
    """Merge annotator rows into one gold record per query."""
    if policy not in POLICIES:
        raise ValueError(f"policy tidak dikenal: {policy}")
    if not exports:
        raise ValueError("tidak ada export")

    names = sorted(exports)
    if policy == "single":
        chosen = annotator or (names[0] if len(names) == 1 else None)
        if chosen is None or chosen not in exports:
            raise ValueError(f"policy single butuh --annotator di antara {names}")
        names = [chosen]

    by_query: dict[str, list[ExportRow]] = {}
    for name in names:
        for row in exports[name]:
            by_query.setdefault(row.query_id, []).append(row)

    golds: list[GoldQuery] = []
    for query_id in sorted(by_query):
        if query_id not in queries:
            raise ValueError(f"query {query_id} tidak ada di query set")
        meta = queries[query_id]
        rows = by_query[query_id]
        present = {row.annotator for row in rows}

        if policy == "intersection" and present != set(names):
            continue

        per_annotator = {
            name: [row for row in rows if row.annotator == name] for name in names
        }
        flags: dict[str, bool] = {}
        for name in names:
            summary_rows = [row for row in per_annotator[name] if row.doc_id is None]
            if summary_rows:
                flags[name] = any(row.answerable for row in summary_rows)
            else:
                flags[name] = any(
                    row.answerable and row.level >= 1 for row in per_annotator[name]
                )

        if policy == "single":
            answerable = flags[names[0]]
        elif policy == "union":
            answerable = any(flags.values())
        else:
            answerable = all(flags.values())

        if not answerable:
            golds.append(
                GoldQuery(
                    query_id=query_id,
                    query=meta.text,
                    slice=meta.slice or _query_slice(per_annotator, names),
                    answerable=False,
                    gold=(),
                    annotators=tuple(names),
                    note=meta.note,
                )
            )
            continue

        docs_by_annotator = _docs_by_annotator(
            [row for name in names for row in per_annotator[name]]
        )
        if policy == "single":
            doc_ids = sorted(docs_by_annotator.get(names[0], {}))
        elif policy == "union":
            doc_ids = sorted({doc for docs in docs_by_annotator.values() for doc in docs})
        else:
            doc_ids = sorted(
                set.intersection(*(set(docs_by_annotator.get(name, {})) for name in names))
                if all(docs_by_annotator.get(name) for name in names)
                else set()
            )

        gold_docs: list[GoldDoc] = []
        for doc_id in doc_ids:
            if policy == "single":
                spans = _spans_for(docs_by_annotator[names[0]][doc_id])
            elif policy == "union":
                spans = _spans_for(
                    [row for name in names for row in docs_by_annotator.get(name, {}).get(doc_id, [])]
                )
            else:
                intervals = intersect_groups(
                    [
                        [(row.start, row.end) for row in docs_by_annotator[name][doc_id]]
                        for name in names
                    ]
                )
                spans = [GoldSpan(start, end) for start, end in intervals]
            if spans:
                gold_docs.append(GoldDoc(doc_id=doc_id, spans=tuple(spans)))

        golds.append(
            GoldQuery(
                query_id=query_id,
                query=meta.text,
                slice=meta.slice or _query_slice(per_annotator, names),
                answerable=answerable,
                gold=tuple(gold_docs),
                annotators=tuple(names),
                note=meta.note,
            )
        )

    return golds


def build_gold_with_addendum(
    rows: Sequence[ExportRow],
    queries: dict[str, QueryMeta],
    *,
    annotator: str,
    addendum_role: str = "addendum",
) -> tuple[list[GoldQuery], list[dict]]:
    """Build adjudicated gold with supplementary addendum evidence.

    The adjudicated rows decide answerability and define the annotator set.
    Rows whose role is ``addendum`` only attach positive evidence spans to an
    already answerable query. They never become a second independent annotator
    and never change an adjudicated answerability flag.
    """
    if addendum_role not in ("addendum", "annotator"):
        raise ValueError(f"addendum_role tidak dikenal: {addendum_role}")
    main = [row for row in rows if row.role != addendum_role]
    addendum = [row for row in rows if row.role == addendum_role]
    golds = build_gold({annotator: main}, queries, policy="single", annotator=annotator)
    positions = {gold.query_id: index for index, gold in enumerate(golds)}
    diagnostics: list[dict] = []

    def with_span(docs: list[GoldDoc], row: ExportRow) -> list[GoldDoc]:
        if row.doc_id is None or row.start is None or row.end is None:
            diagnostics.append(
                {
                    "query_id": row.query_id,
                    "doc_id": row.doc_id,
                    "reason": "addendum tanpa span lengkap",
                }
            )
            return docs
        updated = list(docs)
        for index, doc in enumerate(updated):
            if doc.doc_id != row.doc_id:
                continue
            spans = list(doc.spans)
            replaced = False
            for span_index, span in enumerate(spans):
                if span.start == row.start and span.end == row.end:
                    if row.level > span.level:
                        spans[span_index] = GoldSpan(
                            span.start, span.end, span.quote or row.quote, row.level
                        )
                    replaced = True
                    break
            if not replaced:
                spans.append(GoldSpan(row.start, row.end, row.quote, row.level))
            updated[index] = GoldDoc(doc_id=doc.doc_id, spans=tuple(spans))
            return updated
        updated.append(
            GoldDoc(
                doc_id=row.doc_id,
                spans=(GoldSpan(row.start, row.end, row.quote, row.level),),
            )
        )
        return updated

    for row in addendum:
        position = positions.get(row.query_id)
        if position is None:
            diagnostics.append(
                {"query_id": row.query_id, "reason": "addendum untuk query tidak dikenal"}
            )
            continue
        query = golds[position]
        if not query.answerable:
            diagnostics.append(
                {
                    "query_id": row.query_id,
                    "reason": "addendum pada query yang tidak answerable; answerability dipertahankan",
                }
            )
            continue
        if row.level < 1 or row.doc_id is None:
            continue
        docs = with_span(list(query.gold), row)
        docs.sort(key=lambda doc: doc.doc_id)
        golds[position] = GoldQuery(
            query_id=query.query_id,
            query=query.query,
            slice=query.slice,
            answerable=query.answerable,
            gold=tuple(docs),
            annotators=query.annotators,
            note=query.note,
        )

    return golds, diagnostics


def write_gold(path: Path, golds: Sequence[GoldQuery]) -> int:
    return write_jsonl(path, [gold.to_dict() for gold in golds])


def load_gold(path: Path) -> list[GoldQuery]:
    golds: list[GoldQuery] = []
    for raw in read_jsonl(path):
        golds.append(
            GoldQuery(
                query_id=str(raw["query_id"]),
                query=str(raw["query"]),
                slice=str(raw.get("slice") or ""),
                note=str(raw.get("note") or ""),
                answerable=bool(raw.get("answerable")),
                annotators=tuple(raw.get("annotators") or ()),
                gold=tuple(
                    GoldDoc(
                        doc_id=str(doc["doc_id"]),
                        spans=tuple(
                            GoldSpan(int(start), int(end), level=int(level))
                            for (start, end), level in zip(
                                doc.get("spans", []),
                                doc.get("levels", [1] * len(doc.get("spans", []))),
                            )
                        ),
                    )
                    for doc in raw.get("gold", [])
                ),
            )
        )
    return golds


def summary(golds: Sequence[GoldQuery]) -> dict[str, int]:
    answerable = sum(1 for gold in golds if gold.answerable and gold.gold)
    unanswerable = sum(1 for gold in golds if not gold.answerable)
    skipped = len(golds) - answerable - unanswerable
    docs = sum(len(gold.gold) for gold in golds)
    spans = sum(len(doc.spans) for gold in golds for doc in gold.gold)
    return {
        "queries": len(golds),
        "answerable": answerable,
        "unanswerable": unanswerable,
        "skipped": skipped,
        "gold_docs": docs,
        "gold_spans": spans,
    }
