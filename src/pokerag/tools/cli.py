"""Run a B6 read-only tool directly, without loading a language model.

    pokerag-tools document_version --doc-id bulba:0002363
    pokerag-tools generation_check --entity Treecko --claimed-generation 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pokerag.index.config import load_index_config
from pokerag.tools.catalog import load_document_catalog
from pokerag.tools.registry import build_registry

DEFAULT_INDEX = "configs/index.serve.yaml"
TOOLS = ("document_version", "generation_check")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerag-tools", description=__doc__)
    parser.add_argument("tool", choices=TOOLS)
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--doc-id", default=None)
    parser.add_argument("--entity", default=None)
    parser.add_argument("--claimed-generation", type=int, default=None)
    args = parser.parse_args(argv)

    index_cfg = load_index_config(Path(args.index))
    catalog = load_document_catalog(index_cfg)
    registry = build_registry(catalog, TOOLS)

    arguments: dict = {}
    if args.doc_id is not None:
        arguments["doc_id"] = args.doc_id
    if args.entity is not None:
        arguments["entity"] = args.entity
    if args.claimed_generation is not None:
        arguments["claimed_generation"] = args.claimed_generation

    result = registry.execute(args.tool, arguments)
    print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
