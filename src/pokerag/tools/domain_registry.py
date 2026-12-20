"""Experimental domain registry and conservative question grounding."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from pokerag.tools.base import ToolCall, ToolError, ToolResult
from pokerag.tools.domain import pokemon_lookup, compare_attribute, PUBLIC_FIELDS, OPERATORS
from pokerag.tools.evolution import EvolutionCatalog, evolution_lookup, REGIONS
from pokerag.tools.structured_catalog import StructuredCatalog, normalise_name

DOMAIN_NAMES = frozenset({"pokemon_lookup", "compare_attribute", "evolution_lookup"})
SPECS = {
    "pokemon_lookup": ({"entity", "fields", "form", "game_generation"}, {"entity", "fields"}),
    "compare_attribute": ({"entities", "attribute", "operator", "value", "game_generation"}, {"entities", "attribute", "operator"}),
    "evolution_lookup": ({"entity", "direction", "target", "region"}, {"entity"}),
}
ROMAN = {"i": 1, "ii": 2, "iii": 3, "1": 1, "2": 2, "3": 3}


def is_domain_tools(names):
    return bool(set(names) & DOMAIN_NAMES)


class DomainRegistry:
    def __init__(self, catalog, structured, evolution, enabled, *, max_output_chars=4000, timeout_seconds=2.0):
        if not enabled or set(enabled) - DOMAIN_NAMES:
            raise ValueError("Invalid domain tool allowlist")
        self.catalog, self.structured, self.evolution = catalog, structured, evolution
        self.names = tuple(sorted(enabled))
        self.max_output_chars, self.timeout_seconds = max_output_chars, timeout_seconds

    def schema_sha256(self):
        schema = {n: [sorted(s) for s in SPECS[n]] for n in self.names}
        schema["fields"] = sorted(PUBLIC_FIELDS)
        schema["operators"] = sorted(OPERATORS)
        schema["version"] = "domain-v1"
        return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()

    def execute(self, name, arguments):
        start = time.perf_counter()
        def fail(code, message, authorized=False):
            return ToolResult(name, False, error=code, message=message, authorized=authorized,
                              elapsed_ms=(time.perf_counter()-start)*1000)
        if name not in self.names:
            return fail("not_authorized", "Tool not allowlisted")
        allowed, required = SPECS[name]
        if not isinstance(arguments, dict) or set(arguments)-allowed or required-set(arguments):
            return fail("invalid_arguments", "Invalid argument keys")
        try:
            if name == "pokemon_lookup":
                data = pokemon_lookup(self.structured, **arguments)
            elif name == "compare_attribute":
                data = compare_attribute(self.structured, **arguments)
            else:
                data = evolution_lookup(self.evolution, **arguments)
            rendered = json.dumps(data, ensure_ascii=False)
            elapsed = (time.perf_counter()-start)*1000
            if len(rendered)>self.max_output_chars:
                return fail("output_too_large", "Result exceeds output limit", True)
            if elapsed>self.timeout_seconds*1000:
                return fail("timeout", "Result exceeds time limit", True)
            return ToolResult(name, True, data=data, elapsed_ms=elapsed)
        except ToolError as e:
            return fail(e.code, e.message)
        except (TypeError, ValueError):
            return fail("invalid_arguments", "Invalid argument values")


def build_domain_registry(index_cfg, catalog, enabled, **kwargs):
    import pyarrow.parquet as pq
    rows = pq.read_table(Path(index_cfg.snapshot_dir)/"documents.parquet",
                         columns=["doc_id","title","revid","infobox_json","sections_json","text"]).to_pylist()
    structured = StructuredCatalog.from_rows(rows, index_cfg.snapshot)
    evolution = EvolutionCatalog.from_rows(structured, rows)
    return DomainRegistry(catalog, structured, evolution, enabled, **kwargs)


def mentions(question, structured):
    """Exact non-overlapping species names, longest first; explicit form prefix."""
    q = normalise_name(question)
    found = []
    for record in structured.records():
        name = normalise_name(record.title)
        for m in re.finditer(r"(?<![\w&@&B])"+re.escape(name)+r"(?![\w&@&B])", q):
            form = "base"
            before = q[:m.start()]
            prefix = re.search(r"\b(alolan|galarian|hisuian|paldean|mega|gigantamax|cosplay|partner)\s+$", before)
            start = m.start()
            if prefix:
                form, start = prefix.group(1), prefix.start()
            found.append((start,m.end(),record.title,form))
    selected = []
    for item in sorted(found, key=lambda x: (-(x[1]-x[0]),x[0])):
        if not any(item[0]<y[1] and y[0]<item[1] for y in selected):
            selected.append(item)
    return list(dict.fromkeys((x[2],x[3]) for x in sorted(selected)))


def route(question, structured):
    """Only whole-question templates. Unsupported intents use ordinary RAG."""
    q = normalise_name(question).rstrip("?").strip()
    targets = mentions(question, structured)
    if len(targets)==1:
        entity, form = targets[0]
        label = normalise_name(entity) if form=="base" else form+" "+normalise_name(entity)
        n = re.escape(label)
        if re.fullmatch(rf"(?:which|what) generation (?:is {n} from|is {n}|was {n} introduced in)", q):
            return ToolCall("pokemon_lookup", {"entity":entity,"form":form,"fields":["generation"]})
        m = re.fullmatch(rf"is {n} (?:a |an )?generation (iii|ii|i|[123]) pokemon", q.replace("pok\u00e9mon","pokemon"))
        if m:
            return ToolCall("compare_attribute", {"entities":[{"entity":entity,"form":form}],"attribute":"generation","operator":"equal","value":ROMAN[m.group(1)]})
        if re.fullmatch(rf"(?:what|which) (?:type|types) (?:is|are|does) {n}(?: have)?",q):
            return ToolCall("pokemon_lookup",{"entity":entity,"form":form,"fields":["types"]})
        if re.fullmatch(rf"what egg groups? (?:is {n} in|does {n} belong to)",q):
            return ToolCall("pokemon_lookup",{"entity":entity,"form":form,"fields":["egg_groups"]})
    if len(targets)==2:
        (a,fa),(b,fb)=targets
        na=re.escape(normalise_name(a)); nb=re.escape(normalise_name(b))
        if fa==fb=="base":
            m=re.fullmatch(rf"are {na} and {nb} both in the (.+) egg group",q)
            if m:
                from pokerag.tools.structured_catalog import EGG_GROUPS
                if m.group(1) in {normalise_name(x) for x in EGG_GROUPS}:
                    return ToolCall("compare_attribute",{"entities":[{"entity":a},{"entity":b}],"attribute":"egg_groups","operator":"all_contains","value":m.group(1)})
            m=re.fullmatch(rf"(?:at what level does|how does) {na} evolve into {nb}(?: in (alola|galar|hisui|paldea))?",q)
            if m:
                args={"entity":a,"target":b,"direction":"outgoing"}
                if m.group(1): args["region"]=m.group(1).title()
                return ToolCall("evolution_lookup",args)
    return None


def grounded_call(question, call, structured):
    """Fail closed: model requests must match an independently routed intent."""
    expected = route(question, structured)
    if expected is None or call.name != expected.name:
        return False
    # Canonicalize optional default values and string case; do not change claims.
    def norm(v):
        if isinstance(v,str): return normalise_name(v)
        if isinstance(v,list): return [norm(x) for x in v]
        if isinstance(v,dict): return {k:norm(x) for k,x in v.items() if x is not None and not (k=="form" and x=="base")}
        return v
    return norm(call.arguments)==norm(expected.arguments)


def source_docs(data):
    """Only actual fact provenance, never the top-level target ID by itself."""
    out=[]
    def walk(x):
        if isinstance(x,dict):
            source=x.get("source")
            if isinstance(source,dict) and isinstance(source.get("doc_id"),str):
                out.append(source["doc_id"])
            for v in x.values(): walk(v)
        elif isinstance(x,(list,tuple)):
            for v in x: walk(v)
    walk(data)
    return tuple(dict.fromkeys(out))
