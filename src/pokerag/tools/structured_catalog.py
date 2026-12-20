"""Conservative, snapshot-bound structured facts for domain tools.

This is a derived view, not a new knowledge source. Missing facts are unknown.
No retrieval ranking, model output, or benchmark labels are used.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

EXTRACTION_VERSION = "ref04-catalog-v1"
TYPE_NAMES = frozenset("normal fire water electric grass ice fighting poison ground flying psychic bug rock ghost dragon dark steel fairy".split())
EGG_GROUPS = frozenset(("Monster", "Water 1", "Bug", "Flying", "Field", "Fairy", "Grass", "Human-Like", "Water 3", "Mineral", "Amorphous", "Water 2", "Ditto", "Dragon", "No Eggs Discovered"))
TYPE_PATTERN = "|".join(sorted(TYPE_NAMES))
TYPE_PHRASE = rf"(?:(?:dual-type\s+(?P<dual1>{TYPE_PATTERN})\s*/\s*(?P<dual2>{TYPE_PATTERN}))|(?:(?P<single>{TYPE_PATTERN})-type))"
REGIONS = {"alola": "alolan", "galar": "galarian", "hisui": "hisuian", "paldea": "paldean"}
FIELDS = frozenset(("dex", "generation", "types", "egg_groups", "catch_rate", "height_m", "weight_kg"))


def normalise_name(value: str) -> str:
    # Retain punctuation and gender symbols. Nidoran is not Nidoran female.
    return " ".join(unicodedata.normalize("NFKC", value).replace("\u2019", "'").casefold().split())


@dataclass(frozen=True)
class Source:
    doc_id: str
    revid: int
    snapshot: str
    section: tuple[str, ...]
    quote: str
    infobox_row: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    extraction_version: str = EXTRACTION_VERSION


@dataclass(frozen=True)
class Fact:
    field: str
    value: int | float | tuple[str, ...]
    scope: str  # species, base, or explicitly attested form
    source: Source
    min_game_generation: int | None = None


@dataclass(frozen=True)
class Species:
    doc_id: str
    title: str
    facts: tuple[Fact, ...]

    @property
    def forms(self) -> tuple[str, ...]:
        return tuple(sorted({f.scope for f in self.facts} - {"species", "base"}))


def _list_json(raw: object) -> list:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict) or not isinstance(raw.get("0"), list):
        raise ValueError("Malformed frozen JSON column")
    return raw["0"]


def _type_value(match: re.Match) -> tuple[str, ...]:
    return tuple(x.title() for x in (match.group("dual1"), match.group("dual2"), match.group("single")) if x)


def _groups(text: str) -> tuple[str, ...] | None:
    parts = tuple(text.split(" and "))
    if parts and all(x in EGG_GROUPS for x in parts) and len(set(parts)) == len(parts):
        return parts
    return None


def extract_species(row: Mapping, snapshot: str) -> Species:
    doc_id, revid = str(row["doc_id"]), int(row["revid"])
    title = str(row["title"]).removesuffix(" (Pok\u00e9mon)")
    lines = _list_json(row["infobox_json"])
    sections = _list_json(row["sections_json"])
    text = str(row["text"])
    facts: list[Fact] = []

    def infobox_source(i: int) -> Source:
        return Source(doc_id, revid, snapshot, ("Infobox",), lines[i], infobox_row=i)

    def add_row(field, value, scope, i, min_gen=None):
        facts.append(Fact(field, value, scope, infobox_source(i), min_gen))

    # Dex is species-level. Require a unique number in the infobox.
    dex_matches = [(i, int(m.group(1))) for i, line in enumerate(lines)
                   for m in re.finditer(r"#(\d{3,4})\b", line)]
    if dex_matches and len({x[1] for x in dex_matches}) == 1:
        i, dex = dex_matches[0]
        if 1 <= dex <= 386:
            add_row("dex", dex, "species", i)
            add_row("generation", 1 if dex <= 151 else 2 if dex <= 251 else 3, "species", i)

    # Explicit lead statements bind types to species/form without guessing table order.
    type_rows = set()
    for line in lines:
        parts = [p.strip().casefold() for p in line.split("|")]
        if 1 <= len(parts) <= 2 and all(p in TYPE_NAMES or p in ("unknown", "") for p in parts):
            vals = tuple(p.title() for p in parts if p in TYPE_NAMES)
            if vals:
                type_rows.add(frozenset(vals))
    lead_sections = [s for s in sections if s.get("kind") == "lead"]
    candidates: dict[str, list[Fact]] = {}
    for section in lead_sections:
        start, end = int(section["char_start"]), int(section["char_end"])
        if not 0 <= start <= end <= len(text):
            raise ValueError(f"Invalid section offsets: {doc_id}")
        lead = text[start:end]
        name = re.escape(title)
        patterns = [("base", rf"(?m)^{name}\s*(?:\([^)]*\)\s*)?is\s+(?:a|an)\s+{TYPE_PHRASE}\b")]
        for region, form in REGIONS.items():
            patterns.append((form, rf"\bIn {region},\s+{name}\s+has\s+(?:a|an)\s+{TYPE_PHRASE}\s+regional form,\s+{form}\s+{name}(?!\w)"))
        for scope, pattern in patterns:
            for match in re.finditer(pattern, lead, re.IGNORECASE):
                value = _type_value(match)
                if frozenset(value) not in type_rows:
                    continue
                a, b = start + match.start(), start + match.end()
                source = Source(doc_id, revid, snapshot, tuple(section["heading_path"]), text[a:b],
                                char_start=a, char_end=b)
                candidates.setdefault(scope, []).append(Fact("types", value, scope, source))
    for matches in candidates.values():
        if len({frozenset(m.value) for m in matches}) == 1:
            facts.append(matches[0])

    # Egg groups: explicit labels, explicit qualifiers. No guessing on other syntax.
    egg_rows = [(i, re.fullmatch(r"Egg Groups? (.+)", line.split("|")[0].strip()))
                for i, line in enumerate(lines)]
    egg_rows = [(i, m.group(1)) for i, m in egg_rows if m]
    if len(egg_rows) == 1:
        i, raw = egg_rows[0]
        plain = _groups(raw)
        if plain is not None:
            add_row("egg_groups", plain, "base", i)
        elif re.fullmatch(r".+ Gen VIII\s*\+(?: and .+)?", raw):
            current = _groups(re.sub(r" Gen VIII\s*\+", "", raw))
            if current is not None:
                add_row("egg_groups", current, "base", i, 8)
        elif raw.endswith(" or No Eggs Discovered Cosplay / Cap"):
            base = _groups(raw.removesuffix(" or No Eggs Discovered Cosplay / Cap"))
            if base is not None:
                add_row("egg_groups", base, "base", i)
                add_row("egg_groups", ("No Eggs Discovered",), "cosplay", i)
                add_row("egg_groups", ("No Eggs Discovered",), "cap", i)

    # Numeric facts only when a single unqualified row is available.
    # Do not claim base dimensions for multi-form data with unresolved labels.
    for field, unit in (("height_m", "m"), ("weight_kg", "kg")):
        options = []
        for i, line in enumerate(lines):
            right = line.rsplit("|", 1)[-1].strip()
            if re.fullmatch(rf"0(?:\.0+)? {unit}", right):
                continue  # placeholder, never a factual zero
            if right.endswith(" " + unit):
                options.append((i, re.fullmatch(rf"(\d+(?:\.\d+)?) {unit}", right)))
        # A known form can share values, but the flattened rows don't establish that.
        if len(options) == 1 and options[0][1] and len(type_rows) == 1:
            i, match = options[0]
            if float(match.group(1)) > 0:
                add_row(field, float(match.group(1)), "base", i)
    rates = [(i, re.fullmatch(r"Catch rate (\d+) \([\d.]+%\)", cell.strip()))
             for i, line in enumerate(lines) for cell in line.split("|") if cell.strip().startswith("Catch rate")]
    if len(rates) == 1 and rates[0][1] and 1 <= int(rates[0][1].group(1)) <= 255:
        i, match = rates[0]
        add_row("catch_rate", int(match.group(1)), "base", i)

    return Species(doc_id, title, tuple(facts))


class StructuredCatalog:
    def __init__(self, species: Iterable[Species], snapshot: str):
        self.snapshot = snapshot
        self._by_title: dict[str, list[Species]] = {}
        self._by_id: dict[str, Species] = {}
        for record in species:
            if record.doc_id in self._by_id:
                raise ValueError(f"Duplicate doc_id: {record.doc_id}")
            self._by_id[record.doc_id] = record
            self._by_title.setdefault(normalise_name(record.title), []).append(record)

    def __len__(self):
        return len(self._by_id)

    def records(self) -> tuple[Species, ...]:
        return tuple(self._by_id.values())

    def resolve(self, entity: str, form: str = "base") -> tuple[Species, str]:
        matches = self._by_title.get(normalise_name(entity), [])
        if len(matches) != 1:
            raise ValueError("unknown_entity" if not matches else "ambiguous_entity")
        record = matches[0]
        scope = normalise_name(form)
        if scope != "base" and scope not in record.forms:
            raise ValueError("unknown_form")
        return record, scope

    def lookup(self, entity: str, field: str, *, form: str = "base",
               game_generation: int | None = None) -> Fact | None:
        if field not in FIELDS:
            raise ValueError("unknown_field")
        record, scope = self.resolve(entity, form)
        if game_generation is not None and (type(game_generation) is not int or not 1 <= game_generation <= 9):
            raise ValueError("invalid_game_generation")
        # Species introduction generation is not a form introduction date.
        if field in ("dex", "generation"):
            scope = "species"
        elif game_generation is not None and field != "egg_groups":
            return None
        candidates = [f for f in record.facts if f.field == field and f.scope == scope
                      and (scope == "species" or (game_generation is None and f.min_game_generation is None) or
                           (f.min_game_generation is not None and game_generation is not None
                            and game_generation >= f.min_game_generation))]
        return candidates[0] if len(candidates) == 1 else None

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping], snapshot: str) -> StructuredCatalog:
        return cls((extract_species(row, snapshot) for row in rows), snapshot)

    @classmethod
    def from_parquet(cls, path: Path, snapshot: str) -> StructuredCatalog:
        import pyarrow.parquet as pq
        columns = ["doc_id", "title", "revid", "infobox_json", "sections_json", "text"]
        return cls.from_rows(pq.read_table(path, columns=columns).to_pylist(), snapshot)
