"""Conservative direct evolution facts from frozen lead paragraphs."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

from pokerag.tools.base import ToolError
from pokerag.tools.structured_catalog import Source, StructuredCatalog, _list_json, normalise_name

VERSION = "ref04-evolution-v1"
REGIONS = {"Alola": "Alolan", "Galar": "Galarian", "Hisui": "Hisuian", "Paldea": "Paldean"}
ITEM = r"[A-Z][A-Za-z'-]*(?: [A-Z][A-Za-z'-]*){0,5}"
CONDITION = (
    rf"(?:starting at level [1-9]\d?|at level [1-9]\d?|"
    rf"when exposed to (?:a|an) {ITEM}|"
    rf"when traded while holding (?:a|an) {ITEM}|when traded|"
    rf"when leveled up with high friendship(?: during the (?:day|night))?|"
    rf"when leveled up while holding (?:a|an) {ITEM}(?: during the (?:day|night))?|"
    rf"when leveled up at night starting at level [1-9]\d?)"
)
TRANSITION = re.compile(r",? and evolves (into|from) |, which evolves (into) ")
LEVEL = re.compile(r"(?:starting at|at) level (\d+)\b")


@dataclass(frozen=True)
class Evolution:
    from_entity: str
    to_entity: str
    condition: str
    level: int | None
    region: str | None
    source: Source


def extract_evolutions(row: Mapping, snapshot: str, titles: set[str]) -> tuple[Evolution, ...]:
    title = str(row["title"]).removesuffix(" (Pok\u00e9mon)")
    text = str(row["text"])
    out = []
    names = set(titles) | {normalise_name(prefix + " " + name)
                           for prefix in REGIONS.values() for name in titles}

    def parse_clause(clause):
        for split in range(1, len(clause)):
            if clause[split] != " ":
                continue
            target, condition = clause[:split], clause[split+1:]
            if normalise_name(target) in names and re.fullmatch(CONDITION, condition):
                return target, condition
        return None

    for section in _list_json(row["sections_json"]):
        if section.get("kind") != "lead":
            continue
        start, end = int(section["char_start"]), int(section["char_end"])
        if not 0 <= start <= end <= len(text):
            raise ValueError("invalid_section_offsets")
        lead = text[start:end]
        for line in re.finditer(r"(?m)^[^\n]+", lead):
            raw = line.group()
            region, body = None, raw
            regional = re.match(r"^In (Alola|Galar|Hisui|Paldea), (.+)$", body)
            if regional:
                region, body = regional.groups()
            # A standalone pronoun after a regional introduction is ambiguous.
            # Only allow the first direct 'It' line and explicitly scoped lines.
            prefix = re.match(rf"^(?:It|it|{re.escape(title)}) evolves (into|from) (.+)$", body)
            if not prefix:
                continue
            if not region and body.startswith("It ") and re.search(
                r"(?m)^(?:In (?:Alola|Galar|Hisui|Paldea),|It evolves )", lead[:line.start()]
            ):
                continue
            direction, tail = prefix.groups()
            tail = re.split(r"\. (?=(?:It|They|This|These|In|The|Both|However|Its|While|Neither|Specifics|As|From|All)\b)", tail, maxsplit=1)[0].removesuffix(".")
            transitions = list(TRANSITION.finditer(tail))
            pieces = []
            cursor = 0
            for t in transitions:
                pieces.append(tail[cursor:t.start()])
                cursor = t.end()
            pieces.append(tail[cursor:])
            parsed = [parse_clause(c) for c in pieces]
            if not all(parsed):
                continue
            if direction == "from" and any(t.group(2) for t in transitions):
                continue
            quote_end = line.start() + len(raw) - len(body) + prefix.start(2) + len(tail)
            source = Source(str(row["doc_id"]), int(row["revid"]), snapshot,
                            tuple(section["heading_path"]), lead[line.start():quote_end],
                            char_start=start+line.start(), char_end=start+quote_end,
                            extraction_version=VERSION)
            previous, current = title, direction
            for i, (target, condition) in enumerate(parsed):
                if i:
                    transition = transitions[i-1]
                    current = transition.group(1) or transition.group(2)
                    previous = parsed[i-1][0] if transition.group(2) else title
                a, b = (previous, target) if current == "into" else (target, previous)
                if normalise_name(a) == normalise_name(b):
                    continue
                m = LEVEL.search(condition)
                out.append(Evolution(a, b, condition, int(m.group(1)) if m else None, region, source))
    return tuple(out)


class EvolutionCatalog:
    def __init__(self, structured: StructuredCatalog, edges: Iterable[Evolution]):
        self.structured = structured
        self.edges = tuple(edges)

    @classmethod
    def from_rows(cls, structured: StructuredCatalog, rows: Iterable[Mapping]):
        titles = {normalise_name(r.title) for r in structured.records()}
        return cls(structured, (e for row in rows for e in extract_evolutions(row, structured.snapshot, titles)))

    def lookup(self, *, entity: str, direction: str = "outgoing", target: str | None = None,
               region: str | None = None) -> dict:
        if not isinstance(entity, str) or not entity.strip() or len(entity) > 120:
            raise ToolError("invalid_arguments", "entity must be a nonempty string")
        if direction not in ("outgoing", "incoming"):
            raise ToolError("invalid_arguments", "direction must be outgoing or incoming")
        if target is not None and (not isinstance(target, str) or not target.strip() or len(target)>120):
            raise ToolError("invalid_arguments", "invalid target")
        if region is not None and (not isinstance(region, str) or region.title() not in REGIONS):
            raise ToolError("invalid_arguments", "unsupported region")
        try:
            record, _ = self.structured.resolve(entity)
        except ValueError as exc:
            raise ToolError(str(exc), "Cannot resolve entity") from exc
        name = normalise_name(record.title)
        scope = region.title() if region else None
        unique = {}
        for edge in self.edges:
            a, b = (edge.from_entity, edge.to_entity) if direction=="outgoing" else (edge.to_entity, edge.from_entity)
            if normalise_name(a) != name or edge.region != scope:
                continue
            if target is not None and normalise_name(b) != normalise_name(target):
                continue
            key = (normalise_name(edge.from_entity), normalise_name(edge.to_entity), edge.condition, edge.region)
            unique.setdefault(key, edge)
        relations = list(unique.values())
        return {"entity": record.title, "doc_id": record.doc_id, "direction": direction,
                "target": target, "region": scope, "snapshot": self.structured.snapshot,
                "status": "known" if relations else "unknown", "exhaustive": False,
                "relations": [asdict(e) for e in relations[:8]],
                "truncated": len(relations)>8}


def evolution_lookup(catalog: EvolutionCatalog, **arguments) -> dict:
    return catalog.lookup(**arguments)
