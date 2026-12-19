"""Typed, bounded domain tool contracts. Not registered in canonical B6 yet."""
from __future__ import annotations

from dataclasses import asdict

from pokerag.tools.base import ToolError
from pokerag.tools.structured_catalog import (
    EGG_GROUPS, TYPE_NAMES, StructuredCatalog, normalise_name,
)

# Numeric dimensions and catch rate remain experimental until scope review.
PUBLIC_FIELDS = frozenset(("dex", "generation", "types", "egg_groups"))
SET_FIELDS = frozenset(("types", "egg_groups"))
NUMERIC_FIELDS = PUBLIC_FIELDS - SET_FIELDS
MAX_ENTITIES = 4
MAX_FIELDS = 4
OPERATORS = frozenset(("equal", "all_contains", "shared", "gt", "lt", "ge", "le"))


def _invalid(message):
    raise ToolError("invalid_arguments", message)


def _string(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 120:
        _invalid(f"{name} must be a nonempty string of at most 120 characters")
    return value.strip()


def _game(value):
    if value is not None and (type(value) is not int or not 1 <= value <= 9):
        _invalid("game_generation must be an integer 1-9")


def _resolve(catalog, entity, form):
    entity, form = _string(entity, "entity"), _string(form, "form")
    try:
        return catalog.resolve(entity, form)
    except ValueError as exc:
        raise ToolError(str(exc), f"Cannot resolve {entity!r}, form {form!r}") from exc


def _fact_payload(fact):
    if fact is None:
        return {"status": "unknown", "value": None}
    return {"status": "known", "value": list(fact.value) if isinstance(fact.value, tuple) else fact.value,
            "scope": fact.scope, "min_game_generation": fact.min_game_generation,
            "source": asdict(fact.source)}


def _lookup(catalog, record, scope, field, game_generation):
    # Species introduction is not the introduction of a named form.
    if scope != "base" and field == "generation":
        return None
    return catalog.lookup(record.title, field, form=scope, game_generation=game_generation)


def pokemon_lookup(catalog: StructuredCatalog, *, entity: str, fields: list[str],
                   form: str = "base", game_generation: int | None = None) -> dict:
    _game(game_generation)
    if not isinstance(fields, list) or not 1 <= len(fields) <= MAX_FIELDS:
        _invalid("fields must be a list of 1-4 supported field names")
    if any(not isinstance(f, str) or f not in PUBLIC_FIELDS for f in fields):
        _invalid("unsupported field")
    if len(set(fields)) != len(fields):
        _invalid("duplicate field")
    record, scope = _resolve(catalog, entity, form)
    facts = {f: _fact_payload(_lookup(catalog, record, scope, f, game_generation)) for f in fields}
    known = sum(f["status"] == "known" for f in facts.values())
    return {"entity": record.title, "form": scope, "doc_id": record.doc_id,
            "snapshot": catalog.snapshot, "game_generation": game_generation,
            "status": "known" if known == len(fields) else "partial" if known else "unknown",
            "facts": facts}


def _operand(field, value):
    if field in SET_FIELDS:
        value = _string(value, "value")
        allowed = TYPE_NAMES if field == "types" else EGG_GROUPS
        names = {normalise_name(x): x.title() if field == "types" else x for x in allowed}
        if normalise_name(value) not in names:
            _invalid("unknown attribute value")
        return names[normalise_name(value)]
    if type(value) is not int:
        _invalid("numeric value must be an integer")
    maximum = 3 if field == "generation" else 386
    if not 1 <= value <= maximum:
        _invalid("numeric value outside corpus range")
    return value


def compare_attribute(catalog: StructuredCatalog, *, entities: list[dict],
                      attribute: str, operator: str, value=None,
                      game_generation: int | None = None) -> dict:
    """Compare exact entity/form targets. No inference of breeding compatibility."""
    _game(game_generation)
    if not isinstance(attribute, str) or attribute not in PUBLIC_FIELDS:
        _invalid("unsupported attribute")
    if not isinstance(operator, str) or operator not in OPERATORS:
        _invalid("unsupported operator")
    if not isinstance(entities, list) or not 1 <= len(entities) <= MAX_ENTITIES:
        _invalid("entities must contain 1-4 entity objects")
    if operator == "all_contains" and (attribute not in SET_FIELDS or value is None):
        _invalid("all_contains requires a set attribute and value")
    if operator == "shared" and (attribute not in SET_FIELDS or value is not None or len(entities) < 2):
        _invalid("shared requires at least two targets, a set attribute and no value")
    if operator in ("gt", "lt", "ge", "le") and (attribute not in NUMERIC_FIELDS or
            (len(entities) != (1 if value is not None else 2))):
        _invalid("ordered comparisons require numeric attribute and one target plus value or two targets")
    if operator == "equal" and ((value is None and len(entities) < 2) or
            (value is not None and attribute in SET_FIELDS)):
        _invalid("equal requires two or more targets, or a numeric claim value")
    operand = _operand(attribute, value) if value is not None else None
    resolved = []
    for item in entities:
        if not isinstance(item, dict) or "entity" not in item or set(item) - {"entity", "form"}:
            _invalid("each target must contain entity and optional form")
        resolved.append(_resolve(catalog, item["entity"], item.get("form", "base")))
    if len({(r.doc_id, scope) for r, scope in resolved}) != len(resolved):
        _invalid("duplicate target")
    facts = [_lookup(catalog, r, scope, attribute, game_generation) for r, scope in resolved]
    values = [f.value if f is not None else None for f in facts]
    known = [v for v in values if v is not None]
    complete = len(known) == len(values)
    result = None
    shared = None
    if operator == "all_contains":
        if any(operand not in v for v in known):
            result = False
        elif complete:
            result = True
    elif operator == "shared":
        if known:
            intersection = set(known[0]).intersection(*map(set, known[1:]))
            if not intersection:
                result, shared = False, []
            elif complete:
                result, shared = True, sorted(intersection)
    elif operator == "equal":
        comparable = [frozenset(v) if isinstance(v, tuple) else v for v in known]
        if operand is not None:
            comparable.append(operand)
        if len(set(comparable)) > 1:
            result = False
        elif complete:
            result = True
    elif complete:
        a, b = (values[0], operand) if operand is not None else values
        result = {"gt": a > b, "lt": a < b, "ge": a >= b, "le": a <= b}[operator]
    return {"attribute": attribute, "operator": operator, "value": operand,
            "snapshot": catalog.snapshot, "game_generation": game_generation,
            "status": "unknown" if result is None else "known",
            "result": result, "shared_values": shared,
            "targets": [{"entity": r.title, "form": scope, "doc_id": r.doc_id,
                         "fact": _fact_payload(f)} for (r, scope), f in zip(resolved, facts)]}
