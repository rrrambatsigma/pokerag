"""Read-only audit of structured facts; optionally use an Arrow export for MCP."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pokerag.tools.structured_catalog import StructuredCatalog, EXTRACTION_VERSION

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "pokerag-corpus-v2"
COLUMNS = ("doc_id", "title", "revid", "infobox_json", "sections_json", "text")


def read_export(path):
    # Six length-prefixed UTF-8 strings per row, byte counts and LF separators.
    with path.open("rb") as stream:
        while header := stream.readline():
            values = []
            for i in range(len(COLUMNS)):
                size = int(header if i == 0 else stream.readline())
                raw = stream.read(size)
                if len(raw) != size or stream.read(1) != b"\n":
                    raise ValueError("Malformed Arrow export")
                values.append(raw.decode("utf-8"))
            yield dict(zip(COLUMNS, values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arrow-export", type=Path)
    args = parser.parse_args()
    path = ROOT / "artifacts/corpus" / SNAPSHOT / "documents.parquet"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((ROOT / "artifacts/raw/manifests/snapshot_manifest.json").read_text())
    assert sha == manifest["content_files"]["documents.parquet"]
    if args.arrow_export:
        rows = list(read_export(args.arrow_export))
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(path, columns=list(COLUMNS)).to_pylist()
    catalog = StructuredCatalog.from_rows(rows, SNAPSHOT)
    assert len(catalog) == 386
    originals = {str(row["doc_id"]): row for row in rows}
    counts = Counter()
    facts = 0
    for species in catalog.records():
        assert catalog.resolve(species.title)[0] == species
        for fact in species.facts:
            source = fact.source
            row = originals[species.doc_id]
            assert source.doc_id == species.doc_id and source.revid == int(row["revid"])
            assert source.snapshot == SNAPSHOT
            if source.infobox_row is not None:
                assert source.quote == json.loads(row["infobox_json"])["0"][source.infobox_row]
            else:
                assert source.quote == row["text"][source.char_start:source.char_end]
            counts[(fact.field, fact.scope)] += 1
            facts += 1
    assert {catalog.lookup(r.title, "dex").value for r in catalog.records()} == set(range(1, 387))
    report = {
        "snapshot": SNAPSHOT, "source_sha256": sha, "extraction_version": EXTRACTION_VERSION,
        "input_mode": "arrow_export" if args.arrow_export else "parquet",
        "documents": len(catalog), "facts": facts, "provenance_checks": facts,
        "coverage": {f"{field}:{scope}": n for (field, scope), n in sorted(counts.items())},
        "missing_base_types": [r.title for r in catalog.records() if catalog.lookup(r.title, "types") is None],
        "qualified_egg_groups": [r.title for r in catalog.records()
                                 if any(f.field == "egg_groups" and f.min_game_generation for f in r.facts)],
    }
    out = ROOT / "artifacts/reports/ref04-structured-catalog.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
