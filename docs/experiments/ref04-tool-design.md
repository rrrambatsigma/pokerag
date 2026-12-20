> Historical development record. Diagnostic files referenced below are available in Git commit `9d7a9df`; they are not required for final evaluation.

# REF-04: domain tool design and structured data audit

Status: structured catalog v1 implemented and audited; lookup/comparison contracts implemented standalone; evolution and agent integration pending. Design decision: three model-facing domain tools (pokemon_lookup, evolution_lookup, compare_attribute). Keep document_version internally for provenance and historical compatibility, not exposed in the future B6 tool set. Existing generation_check capabilities must be preserved through the domain tools. Current canonical B6 is unchanged until the new contract and regression tests are ready.

## Audit

Frozen snapshot pokerag-corpus-v2, documents.parquet SHA256 bafddbd9747161116f4522536d29f83b65845b831643be83d5959b121e5c1012 matches manifest. All 386 rows read with Apache Arrow C++ because project Python interpreter is unavailable in MCP sandbox. No external data, no locked queries, no corpus modification. Counts are row/heading availability, not validated field accuracy.

| Signal | Documents |
|---|---:|
| Dex number (first match), unique 1-386 | 386 |
| Type row | 386 |
| Egg group row | 386 |
| Catch rate row | 386 |
| Positive metric height row | 386 |
| Positive metric weight row | 386 |
| Base stats section | 386 |
| Biology / Evolution section | 334 |
| Evolution data section | 101 |
| Lead section | 385 |
| Multiple type rows | 56 |
| Multiple positive height rows | 52 |
| Multiple positive weight rows | 77 |
| Infobox at 20-line ingestion cap | 32 |

Egg group rows all have one matching row per page; 7 pages have explicit exceptions: Pikachu has cosplay/cap restriction; Ralts/Kirlia/Gardevoir and Trapinch/Vibrava/Flygon have Gen VIII+ qualifiers. Preserve qualifiers; do not collapse all values into timeless species attributes. Zero heights/weights and Unknown placeholders are not actual values. Flattened form labels may be lost; never infer regional form by row order alone. Existing type parser takes first matching row; not authoritative for named forms. Evolution sections are offsets into text, not structured edges. A missing heading does not prove no evolution.

## Proposed minimum implementation

- pokemon_lookup: exact species/form resolution, dex, species introduction generation, types, egg groups; add catch rate and dimensions only when scope and provenance are unambiguous. Explicitly distinguish unknown from empty/no eggs discovered. Never default a requested unknown form to base.
- compare_attribute: bounded entities and allowlisted typed operators; shared membership, all_contains, equality and numeric comparison only for compatible units and contexts. Missing input yields unknown rather than false, unless the operator can prove false independently. No arbitrary expressions.
- evolution_lookup: scoped directional relation and condition extraction from lead and evolution sections; preserve game/form qualifiers and source spans, do not infer absence of evolution from extraction failure. Implement after extraction validation; unsupported conditions fall back to RAG.
- Provenance: doc_id, revid, snapshot, exact source row or text span, extraction version; source citations bound to target rather than top-1. All facts derived from the same frozen corpus; no additional knowledge source.

## Evaluation contract

This is a B6 design expansion, not merely a bug fix. Preserve original A5 dev artifacts. Build a new disjoint domain development tool set with ordinary non-tool questions, ambiguous/missing inputs, positive and negative comparisons; include legacy generation cases and entity grounding regression. Keep revision lookup as internal regression rather than user-facing benchmark. Compare matched B4/B6 as a bundled intervention; separate routing, execution, factual correctness, abstention, provenance and cost. Do not use locked test for design. Existing A5 formal tool set remains unavailable; define and lock revised protocol before evaluation. Do not claim a tool benefit from tool-specific questions alone.

## Structured catalog v1

Implementation: `src/pokerag/tools/structured_catalog.py`. Read only, in-memory derived view. The same frozen Parquet is the sole source. Each fact carries scope, doc ID, revision ID, snapshot, extraction version, and either exact infobox row (zero-based) or character span of the lead. A blank heading path for the lead is intentional. Named form resolution is limited to attested facts, not a complete inventory of existing forms. Dex/generation are explicitly species-level; never interpret them as introduction date of a particular form. Unknown form/entity raises an error; missing field returns None. No fuzzy fallback.

| Field/scope | Extracted facts |
|---|---:|
| National Dex / species | 386 |
| Introduction generation / species | 386 |
| Types / base | 385 |
| Types / Alolan | 18 |
| Types / Galarian | 14 |
| Types / Hisuian | 7 |
| Types / Paldean | 1 |
| Egg groups / base | 386 |
| Egg groups / Cosplay or Cap | 2 |
| Catch rate / base | 386 |
| Height (m) / base | 296 |
| Weight (kg) / base | 293 |

Total 2560 facts, all exact source quote/row, doc ID and revision checks passed. The first strict lead matcher missed Mew and Chansey due to redirect notices; anchoring at line boundaries recovered both. Illumise has no usable lead statement, so base types remain unknown rather than guessing from a type row. Regional type facts require an explicit species/form phrase in the lead plus matching infobox value. Named breeds, Mega forms, abilities and evolutionary edges are not extracted in v1. Six qualified egg group facts require explicit game generation VIII or IX; unqualified historical requests return unknown rather than asserting current values for all past games. Dimensions exclude ambiguous multiple values, unknown values and zero placeholders. Catch rate and dimensions are snapshot-reported base values, not independently validated game/form facts; do not expose as historical or arbitrary form values. Counts are extraction coverage, not independently adjudicated accuracy.

Validation: seven new offline unit tests passed under system Python using direct module loading because MCP lacks the project interpreter and dependencies. Full corpus audit used an Arrow C++ length-prefixed UTF-8 export of the verified local Parquet; no retrieval or model calls. Normal user commands: `uv run pytest tests/unit/test_structured_catalog.py` and `uv run python scripts/audit_structured_catalog.py`. The normal PyArrow entrypoint and full project suite have not been executed in MCP. Report: `artifacts/reports/ref04-structured-catalog.json`. Existing tools, prompts and ladder unchanged; no locked test accessed.

Next: validate extraction accuracy with a stratified review, implement bounded typed lookup/comparison contracts, then evaluate conservative evolution extraction separately before exposing that tool. Agent integration follows the contracts, including exact grounding and provenance binding.

## Domain contracts v1

A diagnostic source review examined 16 selected edge-case documents (Geodude, Golbat, Zapdos, Moltres, Meowth, Tauros, Ditto, both Nidoran, Flygon, Ralts, Castform, Illumise, Raichu, Unown, Pikachu) and 12 random remaining documents (seed 42; Seedot, Krabby, Raikou, Lickitung, Cubone, Vaporeon, Kakuna, Tentacool, Torkoal, Solrock, Golem, Kirlia). This was an author inspection of infobox rows and lead prefixes, not an independent fact-level adjudication or accuracy estimate. Form labels and game qualifiers remain important limitations.

Implementation: `src/pokerag/tools/domain.py`. Expose only dex, species introduction generation, types and egg_groups for now. Catch rate and dimensions stay experimental in the catalog. pokemon_lookup accepts 1-4 unique fields and exact entity/form; known/partial/unknown status and per-field provenance. Named form generation is unknown, not the species introduction generation. compare_attribute accepts 1-4 unique entity objects, allowlisted operators equal/all_contains/shared/gt/lt/ge/le, typed operands, and three-valued results. Shared egg group is set intersection, not breeding compatibility. Missing values do not imply false; independently decisive negative witnesses can prove false. No arbitrary expressions. The registry and agent do not yet expose either function.

Seven domain tests passed using direct module loading with system Python. Real corpus smoke: Galarian Zapdos types Fighting/Flying, Pikachu generation 1, Illumise types unknown, Geodude/Golbat all_contains Mineral false, Geodude/Onix shared Mineral true, Ralts/Geodude all_contains Mineral unknown. Source IDs and revision references appear in results. Full project pytest, registry integration and model evaluation remain pending. Next: evolution extraction contract and then agent grounding, schema registration, citation binding and routing.
