"""SFT v2 dataset shape, evolution binding, and final gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import pyarrow.parquet as pq

from pokerag.sft import facts_v2
from pokerag.sft.v2 import load_dataset, validate_dataset
from pokerag.llm.prompts import load_prompt_set

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/sft/v2"
CORPUS = ROOT / "artifacts/corpus/pokerag-corpus-v2"


def test_evolution_is_one_direct_edge_and_subject_bound() -> None:
    if not (CORPUS / 'chunks/heading.parquet').is_file() or not (CORPUS / 'documents.parquet').is_file():
        pytest.skip('Local corpus snapshot required')
    chunks = {}
    for row in pq.read_table(CORPUS / "chunks/heading.parquet").to_pylist():
        chunks.setdefault(row["doc_id"], []).append((json.loads(row["heading_path"]), row["text"] or ""))
    documents = {row["title"]: row for row in pq.read_table(CORPUS / "documents.parquet").to_pylist()}

    charmander = documents["Charmander (Pokémon)"]
    facts = facts_v2.extract("Charmander", charmander["doc_id"], int(charmander["revid"]), chunks[charmander["doc_id"]])
    evolution = next(fact for fact in facts if fact.kind == "evolution")
    assert evolution.values == ("Charmeleon", "level", "16")
    assert "Charizard" not in evolution.values

    shedinja = documents["Shedinja (Pokémon)"]
    facts = facts_v2.extract("Shedinja", shedinja["doc_id"], int(shedinja["revid"]), chunks[shedinja["doc_id"]])
    assert not [fact for fact in facts if fact.kind == "evolution"]


def test_v2_dataset_shape_and_final_gates() -> None:
    required = [DATA / name for name in ('items.jsonl', 'examples.jsonl', 'train.jsonl', 'val.jsonl')]
    required += [CORPUS / 'documents.parquet', CORPUS / 'chunks/heading.parquet', ROOT.parent / 'pokerag-annotator/data/queries.csv', ROOT / 'artifacts/complex/manifest.jsonl']
    if not all(p.is_file() for p in required):
        pytest.skip('Local SFT dataset, corpus and annotation artifacts required')
    items, train, val = load_dataset(DATA)
    assert len(items) == 100
    assert sum(1 for item in items if item.category.startswith("single_")) == 80
    assert sum(1 for item in items if not item.category.startswith("single_")) == 20
    assert len(train) == 249
    assert len(val) == 51
    assert len(train) + len(val) == 300
    assert {variant: sum(1 for example in train + val if example.variant == variant) for variant in ("clean", "hard", "abstain")} == {
        "clean": 100,
        "hard": 100,
        "abstain": 100,
    }

    documents = pq.read_table(CORPUS / "documents.parquet").to_pylist()
    chunks = {}
    for row in pq.read_table(CORPUS / "chunks/heading.parquet").to_pylist():
        chunks.setdefault(row["doc_id"], []).append((json.loads(row["heading_path"]), row["text"] or ""))
    prompt_set = load_prompt_set(ROOT / "configs/prompts/grounded_system.txt", ROOT / "configs/prompts/grounded_user.txt")
    from pokerag.sft.facts import entity_from_title
    from pokerag.sft.v2 import _benchmark_entities

    names = [entity_from_title(doc["title"]) for doc in documents]
    banned, _ = _benchmark_entities(
        ROOT.parent / "pokerag-annotator/data/queries.csv",
        ROOT / "artifacts/complex/manifest.jsonl",
        ROOT / "data/benchmark/qrels/dev.jsonl",
        names,
    )
    report = validate_dataset(items, train, val, prompt_set, documents, chunks, banned)
    assert report["ok"], report["errors"][:5]


def test_reversed_support_keeps_claim_citations_bound() -> None:
    from pokerag.sft.facts import CATCH_RATE, EGG_GROUP, Fact
    from pokerag.sft.v2 import Candidate, ItemV2, _make_example

    def candidate(entity, value, percent, kind=CATCH_RATE):
        fact = Fact(kind, entity, f"doc-{entity}", 1, "Infobox", (value, percent) if kind == CATCH_RATE else (value,))
        return Candidate(entity, kind, fact, f"{entity} has {value}.", "Infobox", "", "")

    a = candidate("Alpha", "45", "11.9")
    b = candidate("Beta", "190", "35.2")
    d1 = candidate("Gamma", "60", "14.8")
    d2 = candidate("Delta", "75", "17.5")
    item = ItemV2(
        "t1", "train", "catch_compare", ("Alpha", "Beta"),
        "Which is higher, Alpha or Beta, and by how much?",
        (a, b),
        "Alpha has 45 [{1}], Beta has 190 [{2}]. Beta is higher by 145 [{1}][{2}].",
        ("45", "190", "145"),
    )
    example = None
    for seed in range(200):
        candidate_example = _make_example(item, "clean", [a, b, d1, d2], seed)
        if candidate_example.supporting_positions == (2, 1):
            example = candidate_example
            break
    assert example is not None, "no shuffle reversed the support"
    assert "Alpha has 45 [2]" in example.target["answer"]
    assert "Beta has 190 [1]" in example.target["answer"]
    assert example.target["citations"] == [1, 2]
