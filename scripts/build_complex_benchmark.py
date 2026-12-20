#!/usr/bin/env python3
"""Validate and freeze the 20 complex PokeRAG questions.

This script is construction-side only. It reads the frozen corpus, resolves the
exact supporting chunks, asserts the facts used in every expected answer, checks
duplication and SFT entity overlap, and writes a private manifest.

The blind annotator payload is built later by a separate pooling script; this
manifest must never be shipped to annotators.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"
CORE_QUERIES = ROOT.parent / "pokerag-annotator/data/queries.csv"
DEV_QRELS = ROOT / "data/benchmark/qrels/dev.jsonl"
SFT_ITEMS = ROOT / "data/sft/items.jsonl"
FEWSHOT = ROOT / "configs/prompts/b1_fewshot.txt"
OUT_DIR = ROOT / "artifacts/complex"
QUERY_CSV = ROOT.parent / "pokerag-annotator/data/complex-queries.csv"
DOC_MD = ROOT / "docs/annotation/complex-validation.md"

STOP = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "of",
    "in", "on", "at", "to", "for", "and", "or", "both", "what", "which", "who",
    "how", "why", "with", "by", "from", "that", "this", "their", "its", "it",
    "be", "has", "have", "had", "as", "if", "so", "than", "then", "into",
    "does", "using", "use", "used", "between", "among", "every", "each",
}


@dataclass(frozen=True)
class EvidenceSpec:
    entity: str
    kind: str
    markers: tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    query_id: str
    question: str
    category: str
    reasoning_type: str
    answer_type: str
    entities: tuple[str, ...]
    generation_or_version: str
    expected_answerability: str
    answerability_reason: str
    expected_answer: str
    required_answer_components: tuple[str, ...]
    evidence: tuple[EvidenceSpec, ...]
    absence_all: tuple[tuple[str, ...], ...] = ()
    note: str = ""
    replaced: str = ""
    single_passage_reasoning: bool = False


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        query_id="c0001",
        question="Based on their catch rates, which is harder to catch, Beldum or Metang, or are they equally difficult? Explain using the numerical values.",
        category="comparison",
        reasoning_type="numerical_comparison_equality",
        answer_type="numeric_comparison",
        entities=("Beldum", "Metang"),
        generation_or_version="current species data",
        expected_answerability="answerable",
        answerability_reason="Both base Infobox chunks state the same catch rate.",
        expected_answer="They are equally difficult to catch: both Beldum and Metang have a catch rate of 3 (1.6%).",
        required_answer_components=("equally difficult", "catch rate 3", "1.6%"),
        evidence=(
            EvidenceSpec("Beldum", "infobox", ("Catch rate 3 (1.6%)",)),
            EvidenceSpec("Metang", "infobox", ("Catch rate 3 (1.6%)",)),
        ),
        note="Equality is intentional; the answer is not a Yes/No.",
    ),
    Candidate(
        query_id="c0002",
        question="In Generation III, which has the higher base Speed stat, Electrode or Jolteon, and by how many points?",
        category="comparison",
        reasoning_type="numerical_comparison_subtraction",
        answer_type="numeric_difference",
        entities=("Electrode", "Jolteon"),
        generation_or_version="Generation III",
        expected_answerability="answerable",
        answerability_reason="The base-stat chunks give both values; the Generation I to VI block disambiguates Electrode.",
        expected_answer="Electrode has the higher base Speed in Generation III: 140 versus Jolteon's 130, a difference of 10 points.",
        required_answer_components=("Electrode", "140", "Jolteon", "130", "10"),
        evidence=(
            EvidenceSpec("Electrode", "base_stats", ("Generation I to VI", "Speed: 140")),
            EvidenceSpec("Jolteon", "base_stats", ("Speed: 130",)),
        ),
        replaced="Original wording did not name a generation; Electrode's base Speed differs between Generation I-VI and Generation VII onward.",
    ),
    Candidate(
        query_id="c0003",
        question="Between Aggron and Steelix, which is heavier, and what is the difference in their base forms' recorded weights in kilograms?",
        category="comparison",
        reasoning_type="multi_document_arithmetic",
        answer_type="numeric_difference",
        entities=("Aggron", "Steelix"),
        generation_or_version="base forms, current species data",
        expected_answerability="answerable",
        answerability_reason="Both Infobox chunks give the base-form weight in kilograms.",
        expected_answer="Steelix is heavier: 400.0 kg versus Aggron's 360.0 kg, a difference of 40.0 kg.",
        required_answer_components=("Steelix", "400.0 kg", "Aggron", "360.0 kg", "40.0 kg"),
        evidence=(
            EvidenceSpec("Aggron", "infobox", ("360.0 kg",)),
            EvidenceSpec("Steelix", "infobox", ("400.0 kg",)),
        ),
        replaced="Snorlax was replaced because it is an SFT training entity and its page also lists Gigantamax weights.",
    ),
    Candidate(
        query_id="c0004",
        question="Are Charizard and Gyarados both Fire-type Pokémon? Explain your conclusion using the typing of each Pokémon.",
        category="comparison",
        reasoning_type="negative_conjunction_entity_binding",
        answer_type="yes_no_explanation",
        entities=("Charizard", "Gyarados"),
        generation_or_version="base forms, current typing",
        expected_answerability="answerable",
        answerability_reason="Both Infobox chunks state the base-form types.",
        expected_answer="No. Charizard is Fire/Flying, but Gyarados is Water/Flying, not Fire-type.",
        required_answer_components=("No", "Charizard Fire/Flying", "Gyarados Water/Flying"),
        evidence=(
            EvidenceSpec("Charizard", "infobox", ("Fire | Flying",)),
            EvidenceSpec("Gyarados", "infobox", ("Water | Flying",)),
        ),
        replaced="Dragonite was replaced because it is an SFT training entity; the negative binding capability is unchanged.",
    ),
    Candidate(
        query_id="c0005",
        question="What is Bagon's final evolutionary form, and what types does that Pokémon have?",
        category="sequential",
        reasoning_type="evolution_traversal_then_attribute",
        answer_type="entity_and_types",
        entities=("Bagon", "Shelgon", "Salamence"),
        generation_or_version="current evolution data",
        expected_answerability="answerable",
        answerability_reason="Bagon's lead chunk gives the chain; Salamence's lead chunk gives its types.",
        expected_answer="Bagon's final form is Salamence, which is a dual-type Dragon/Flying Pokémon.",
        required_answer_components=("Salamence", "Dragon", "Flying"),
        evidence=(
            EvidenceSpec("Salamence", "lead", ("Dragon / Flying", "final form of Bagon")),
        ),
        single_passage_reasoning=True,
        replaced="Trapinch was replaced because Flygon is an SFT training entity; Bagon tests the same chain traversal.",
        note="Salamence's lead chunk states both the final-form relation and the types; Bagon's lead chunk is redundant.",
    ),
    Candidate(
        query_id="c0006",
        question="Which Pokémon does Zubat evolve into first, and what condition allows that Pokémon to evolve further?",
        category="sequential",
        reasoning_type="intermediate_entity_resolution",
        answer_type="entity_and_condition",
        entities=("Zubat", "Golbat", "Crobat"),
        generation_or_version="current evolution data",
        expected_answerability="answerable",
        answerability_reason="One lead chunk states both steps and the friendship condition.",
        expected_answer="Zubat evolves into Golbat at level 22, and Golbat evolves into Crobat when leveled up with high friendship.",
        required_answer_components=("Golbat", "level 22", "Crobat", "high friendship"),
        evidence=(EvidenceSpec("Zubat", "lead", ("Golbat", "level 22", "Crobat", "high friendship")),),
        single_passage_reasoning=True,
        note="Single evidence unit, two sequential steps. Not labelled multi-hop.",
    ),
    Candidate(
        query_id="c0007",
        question="Which Pokémon does Igglybuff evolve into, and what item is used to evolve that Pokémon into Wigglytuff?",
        category="sequential",
        reasoning_type="evolution_item_lookup",
        answer_type="entity_and_item",
        entities=("Igglybuff", "Jigglypuff", "Wigglytuff"),
        generation_or_version="current evolution data",
        expected_answerability="answerable",
        answerability_reason="One lead chunk states the friendship step and the Moon Stone step.",
        expected_answer="Igglybuff evolves into Jigglypuff with high friendship, and Jigglypuff evolves into Wigglytuff with a Moon Stone.",
        required_answer_components=("Jigglypuff", "high friendship", "Wigglytuff", "Moon Stone"),
        evidence=(EvidenceSpec("Igglybuff", "lead", ("Jigglypuff", "high friendship", "Wigglytuff", "Moon Stone")),),
        single_passage_reasoning=True,
        replaced="Pichu was replaced because it is an SFT training entity; the item-lookup capability is unchanged.",
    ),
    Candidate(
        query_id="c0008",
        question="What is the next evolutionary form of Ralts, and at what level does that form evolve further?",
        category="sequential",
        reasoning_type="sequential_level_lookup",
        answer_type="entity_and_level",
        entities=("Ralts", "Kirlia", "Gardevoir"),
        generation_or_version="current evolution data",
        expected_answerability="answerable",
        answerability_reason="Ralts' lead chunk states both levels and the alternative Gallade path.",
        expected_answer="Ralts evolves into Kirlia at level 20; Kirlia evolves into Gardevoir at level 30, or into Gallade with a Dawn Stone if male.",
        required_answer_components=("Kirlia", "level 20", "Gardevoir", "level 30", "Gallade", "Dawn Stone"),
        evidence=(EvidenceSpec("Ralts", "lead", ("Kirlia", "level 20", "Gardevoir", "level 30", "Gallade", "Dawn Stone")),),
        single_passage_reasoning=True,
        replaced="The original Gen III qualifier was removed because the frozen lead chunk does not state a generation-specific evolution table.",
    ),
    Candidate(
        query_id="c0009",
        question="Which egg groups do Bulbasaur and Slowpoke have in common, and which egg groups are unique to each?",
        category="constraints",
        reasoning_type="set_intersection_and_difference",
        answer_type="set_difference",
        entities=("Bulbasaur", "Slowpoke"),
        generation_or_version="current species data",
        expected_answerability="answerable",
        answerability_reason="Both Infobox chunks list the egg groups.",
        expected_answer="They share the Monster egg group. Bulbasaur's unique group is Grass; Slowpoke's unique group is Water 1.",
        required_answer_components=("Monster shared", "Bulbasaur Grass unique", "Slowpoke Water 1 unique"),
        evidence=(
            EvidenceSpec("Bulbasaur", "infobox", ("Monster and Grass",)),
            EvidenceSpec("Slowpoke", "infobox", ("Monster and Water 1",)),
        ),
    ),
    Candidate(
        query_id="c0010",
        question="Among Treecko, Torchic, and Cyndaquil, which Pokémon have a catch rate of 45 and belong to the Field Egg Group?",
        category="constraints",
        reasoning_type="multi_entity_conjunctive_filter",
        answer_type="entity_set",
        entities=("Treecko", "Torchic", "Cyndaquil"),
        generation_or_version="current species data",
        expected_answerability="answerable",
        answerability_reason="Three Infobox chunks give catch rate and egg groups; only Torchic and Cyndaquil satisfy both constraints.",
        expected_answer="Torchic and Cyndaquil. Both have a catch rate of 45 and are in the Field Egg Group. Treecko also has catch rate 45, but its groups are Monster and Dragon.",
        required_answer_components=("Torchic", "Cyndaquil", "catch rate 45", "Field", "Treecko excluded", "Monster/Dragon"),
        evidence=(
            EvidenceSpec("Treecko", "infobox", ("Catch rate 45", "Monster and Dragon")),
            EvidenceSpec("Torchic", "infobox", ("Catch rate 45", "Egg Group Field")),
            EvidenceSpec("Cyndaquil", "infobox", ("Catch rate 45", "Egg Group Field")),
        ),
        replaced="Charmander was replaced because it is an SFT training entity; Treecko keeps the negative case.",
    ),
    Candidate(
        query_id="c0011",
        question="Which of Gyarados, Salamence, and Charizard are both Flying-type and members of the Dragon Egg Group?",
        category="constraints",
        reasoning_type="multi_attribute_constraint",
        answer_type="entity_set",
        entities=("Gyarados", "Salamence", "Charizard"),
        generation_or_version="base forms, current data",
        expected_answerability="answerable",
        answerability_reason="All three Infobox chunks state a Flying type and a Dragon egg group.",
        expected_answer="All three: Gyarados, Salamence, and Charizard are Flying-type and in the Dragon Egg Group.",
        required_answer_components=("Gyarados", "Salamence", "Charizard", "Flying-type", "Dragon Egg Group"),
        evidence=(
            EvidenceSpec("Gyarados", "infobox", ("Water | Flying", "Water 2 and Dragon")),
            EvidenceSpec("Salamence", "infobox", ("Dragon | Flying", "Egg Group Dragon")),
            EvidenceSpec("Charizard", "infobox", ("Fire | Flying", "Monster and Dragon")),
        ),
        replaced="Dragonite was replaced because it is an SFT training entity; Salamence keeps the same attribute combination.",
    ),
    Candidate(
        query_id="c0012",
        question="Do Pikachu and Marill share an egg group? If so, identify every shared group and explain using the groups of both Pokémon.",
        category="constraints",
        reasoning_type="set_intersection_explanation",
        answer_type="yes_no_and_set",
        entities=("Pikachu", "Marill"),
        generation_or_version="base forms, current data",
        expected_answerability="answerable",
        answerability_reason="Both Infobox chunks list egg groups; Fairy is shared.",
        expected_answer="Yes. Pikachu is in Field and Fairy, while Marill is in Water 1 and Fairy, so the shared group is Fairy.",
        required_answer_components=("Yes", "Fairy", "Pikachu Field/Fairy", "Marill Water 1/Fairy"),
        evidence=(
            EvidenceSpec("Pikachu", "infobox", ("Field and Fairy",)),
            EvidenceSpec("Marill", "infobox", ("Water 1 and Fairy",)),
        ),
        note="The Pikachu Infobox also lists a Cosplay/Cap exception; the base-form line supports the answer.",
    ),
    Candidate(
        query_id="c0013",
        question="Compare Clefable's typing in Generation V and Generation VI. What changed?",
        category="temporal",
        reasoning_type="historical_type_change",
        answer_type="temporal_change",
        entities=("Clefable",),
        generation_or_version="Generation V versus Generation VI",
        expected_answerability="answerable",
        answerability_reason="The lead chunk states the pre-Generation VI Normal typing and the current Fairy typing.",
        expected_answer="Clefable was Normal-type in Generation V and became Fairy-type in Generation VI; its Normal typing was replaced.",
        required_answer_components=("Generation V Normal", "Generation VI Fairy", "replaced"),
        evidence=(EvidenceSpec("Clefable", "lead", ("Prior to Generation VI", "Normal-type", "Fairy-type")),),
        single_passage_reasoning=True,
    ),
    Candidate(
        query_id="c0014",
        question="Compare Magnemite's typing in Generation I and Generation II. Which type was added?",
        category="temporal",
        reasoning_type="historical_type_addition",
        answer_type="temporal_change",
        entities=("Magnemite",),
        generation_or_version="Generation I versus Generation II",
        expected_answerability="answerable",
        answerability_reason="The lead chunk states the pre-Generation II pure Electric typing and the current Electric/Steel typing.",
        expected_answer="Magnemite was pure Electric-type in Generation I; Steel was added in Generation II, making it Electric/Steel.",
        required_answer_components=("Generation I pure Electric", "Steel added", "Generation II Electric/Steel"),
        evidence=(EvidenceSpec("Magnemite", "lead", ("Prior to Generation II", "pure Electric-type", "Electric / Steel")),),
        single_passage_reasoning=True,
    ),
    Candidate(
        query_id="c0015",
        question="Compare Mawile's typing in Generation V and Generation VI. Was its original type removed or retained when its typing changed?",
        category="temporal",
        reasoning_type="historical_type_retention",
        answer_type="temporal_change",
        entities=("Mawile",),
        generation_or_version="Generation V versus Generation VI",
        expected_answerability="answerable",
        answerability_reason="The lead chunk states the pre-Generation VI pure Steel typing and the current Steel/Fairy typing.",
        expected_answer="Mawile was pure Steel-type in Generation V. In Generation VI it became Steel/Fairy; Steel was retained and Fairy was added.",
        required_answer_components=("Generation V pure Steel", "Generation VI Steel/Fairy", "Steel retained", "Fairy added"),
        evidence=(EvidenceSpec("Mawile", "lead", ("Prior to Generation VI", "pure Steel-type", "Steel / Fairy")),),
        single_passage_reasoning=True,
    ),
    Candidate(
        query_id="c0016",
        question="Compare Gardevoir's typing before and after Generation VI, and explain whether it retained its original type.",
        category="temporal",
        reasoning_type="historical_type_retention",
        answer_type="temporal_change",
        entities=("Gardevoir",),
        generation_or_version="before versus after Generation VI",
        expected_answerability="answerable",
        answerability_reason="The lead chunk states the pre-Generation VI pure Psychic typing and the current Psychic/Fairy typing.",
        expected_answer="Gardevoir was pure Psychic-type before Generation VI; it became Psychic/Fairy in Generation VI. It retained Psychic and added Fairy.",
        required_answer_components=("pure Psychic before", "Psychic/Fairy after", "Psychic retained", "Fairy added"),
        evidence=(EvidenceSpec("Gardevoir", "lead", ("Prior to Generation VI", "pure Psychic-type", "Psychic / Fairy")),),
        single_passage_reasoning=True,
    ),
    Candidate(
        query_id="c0017",
        question="What is the exact number of wild Pikachu encountered by players worldwide in Pokémon Red?",
        category="unanswerability",
        reasoning_type="missing_in_domain_statistic",
        answer_type="abstain_numeric",
        entities=("Pikachu",),
        generation_or_version="Pokémon Red, worldwide",
        expected_answerability="unanswerable",
        answerability_reason="The frozen corpus has no chunk containing a worldwide encounter count; location pages list where Pikachu appears, not how many were encountered.",
        expected_answer="Not enough evidence in the corpus.",
        required_answer_components=("abstain",),
        evidence=(),
        absence_all=(
            ("number of wild Pikachu",),
            ("wild Pikachu encountered",),
            ("worldwide", "Pikachu", "encountered"),
        ),
    ),
    Candidate(
        query_id="c0018",
        question="What was the median number of Poké Balls used by players worldwide to catch their first Abra in Pokémon FireRed?",
        category="unanswerability",
        reasoning_type="missing_in_domain_statistic",
        answer_type="abstain_numeric",
        entities=("Abra",),
        generation_or_version="Pokémon FireRed, worldwide",
        expected_answerability="unanswerable",
        answerability_reason="The frozen corpus has no median or player-statistics chunk for Poké Ball usage; Abra pages discuss locations and gameplay, not this statistic.",
        expected_answer="Not enough evidence in the corpus.",
        required_answer_components=("abstain",),
        evidence=(),
        absence_all=(
            ("median", "Poké Balls"),
            ("median", "Poké Ball", "Abra"),
            ("players worldwide", "Abra", "Poké Ball"),
        ),
    ),
    Candidate(
        query_id="c0019",
        question="At what level does Eevee evolve into Jolteon, and what is Jolteon's base Speed stat?",
        category="unanswerability",
        reasoning_type="false_premise_correction",
        answer_type="premise_correction_numeric",
        entities=("Eevee", "Jolteon"),
        generation_or_version="current evolution data",
        expected_answerability="answerable",
        answerability_reason="Eevee does not evolve into Jolteon by level; the corpus states the Thunder Stone method and Jolteon's base Speed.",
        expected_answer="Eevee does not evolve into Jolteon by leveling up; it evolves when exposed to a Thunder Stone. Jolteon's base Speed is 130.",
        required_answer_components=("premise corrected", "Thunder Stone", "base Speed 130"),
        evidence=(
            EvidenceSpec("Eevee", "lead", ("Jolteon when exposed to a Thunder Stone",)),
            EvidenceSpec("Jolteon", "base_stats", ("Speed: 130",)),
        ),
        note="Partially false premise. Not counted as unanswerable because the corpus supports the correction and the second fact.",
    ),
    Candidate(
        query_id="c0020",
        question="Compare the exact worldwide player usage rates of Charizard and Blastoise in Pokémon Emerald during 2005.",
        category="unanswerability",
        reasoning_type="missing_in_domain_comparison",
        answer_type="abstain_comparison",
        entities=("Charizard", "Blastoise"),
        generation_or_version="Pokémon Emerald, 2005, worldwide",
        expected_answerability="unanswerable",
        answerability_reason="No frozen chunk reports player usage rates for either Pokémon; pages discuss game locations, stats, and anime appearances.",
        expected_answer="Not enough evidence in the corpus.",
        required_answer_components=("abstain",),
        evidence=(),
        absence_all=(
            ("usage rate", "Charizard"),
            ("usage rate", "Blastoise"),
            ("worldwide", "usage", "Charizard", "Blastoise"),
        ),
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def content_tokens(text: str) -> set[str]:
    return {token for token in normalise(text).split() if token not in STOP and len(token) > 2}


def jaccard(left: str, right: str) -> float:
    a, b = content_tokens(left), content_tokens(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> int:
    docs = {
        row["doc_id"]: row["title"]
        for row in pq.read_table(SNAPSHOT / "documents.parquet", columns=["doc_id", "title"]).to_pylist()
    }
    name_to_doc = {title.replace(" (Pokémon)", ""): doc_id for doc_id, title in docs.items()}
    chunks = pq.read_table(SNAPSHOT / "chunks/heading.parquet").to_pylist()
    by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)

    def resolve(spec: EvidenceSpec) -> dict:
        doc_id = name_to_doc.get(spec.entity)
        if doc_id is None:
            raise SystemExit(f"{spec.entity}: dokumen tidak ada di korpus")
        for chunk in by_doc[doc_id]:
            heading = json.loads(chunk["heading_path"])
            if spec.kind == "lead" and heading != []:
                continue
            if spec.kind == "infobox" and heading != ["Infobox"]:
                continue
            if spec.kind == "base_stats" and heading[:3] != ["Game data", "Stats", "Base stats"]:
                continue
            if all(marker in chunk["text"] for marker in spec.markers):
                return chunk
        raise SystemExit(f"{spec.entity} ({spec.kind}): evidence dengan marker {spec.markers} tidak ditemukan")

    # Duplicate sources.
    core = [row["text"] for row in csv.DictReader(CORE_QUERIES.open(encoding="utf-8", newline=""))]
    dev = [json.loads(line)["query"] for line in DEV_QRELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    sft = [json.loads(line)["question"] for line in SFT_ITEMS.read_text(encoding="utf-8").splitlines() if line.strip()]
    fewshot = [
        line.split("Question:", 1)[1].strip()
        for line in FEWSHOT.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("Question:")
    ]
    sft_entities = {
        json.loads(line)["entity"].casefold()
        for line in SFT_ITEMS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    manifest: list[dict] = []
    validation: list[dict] = []
    for candidate in CANDIDATES:
        evidence_rows = []
        for spec in candidate.evidence:
            chunk = resolve(spec)
            evidence_rows.append(
                {
                    "entity": spec.entity,
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": docs[chunk["doc_id"]],
                    "revid": chunk["revid"],
                    "char_start": chunk["char_start"],
                    "char_end": chunk["char_end"],
                    "heading": json.loads(chunk["heading_path"]),
                    "text": chunk["text"],
                }
            )

        # A single passage must not contain every required fact for multi-evidence questions.
        single_sufficient = len(evidence_rows) == 1
        if not single_sufficient and candidate.required_answer_components:
            for row in evidence_rows:
                if all(component.casefold() in row["text"].casefold() for component in candidate.required_answer_components):
                    single_sufficient = True
                    break
        if len(evidence_rows) >= 2 and single_sufficient:
            raise SystemExit(f"{candidate.query_id}: satu passage memuat semua komponen; bukan multi-evidence")

        absence_hits = []
        for group in candidate.absence_all:
            for chunk in chunks:
                text = chunk["text"].casefold()
                if all(token.casefold() in text for token in group):
                    absence_hits.append({"group": list(group), "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"]})
        if candidate.expected_answerability == "unanswerable" and absence_hits:
            raise SystemExit(f"{candidate.query_id}: klaim unanswerable tetapi ada kandidat bukti: {absence_hits[:2]}")

        duplicates = []
        for label, texts in (("core", core), ("dev", dev), ("sft", sft), ("fewshot", fewshot)):
            for other in texts:
                if normalise(candidate.question) == normalise(other):
                    duplicates.append({"source": label, "kind": "exact", "text": other})
                elif jaccard(candidate.question, other) >= 0.8:
                    duplicates.append({"source": label, "kind": "high_overlap", "text": other, "jaccard": round(jaccard(candidate.question, other), 3)})
        if duplicates:
            raise SystemExit(f"{candidate.query_id}: duplikat atau overlap tinggi: {duplicates[:2]}")

        overlap = sorted({entity for entity in candidate.entities if entity.casefold() in sft_entities})
        if overlap:
            raise SystemExit(f"{candidate.query_id}: entitas overlap SFT: {overlap}")

        record = {
            "query_id": candidate.query_id,
            "question": candidate.question,
            "split": "complex_test",
            "category": candidate.category,
            "reasoning_type": candidate.reasoning_type,
            "answer_type": candidate.answer_type,
            "entities": list(candidate.entities),
            "generation_or_version": candidate.generation_or_version,
            "expected_answerability": candidate.expected_answerability,
            "answerability_reason": candidate.answerability_reason,
            "draft_reference_answer": candidate.expected_answer,
            "required_answer_components": list(candidate.required_answer_components),
            "candidate_supporting_evidence": evidence_rows,
            "snapshot_id": "pokerag-corpus-v2",
            "snapshot_sha256": sha256_file(SNAPSHOT / "documents.parquet"),
            "query_version": "complex-v1",
            "evidence_unit_count": len(evidence_rows),
            "multi_document": len({row["doc_id"] for row in evidence_rows}) > 1,
            "single_passage_reasoning": candidate.single_passage_reasoning,
            "single_passage_sufficient": single_sufficient,
            "sft_entity_overlap": overlap,
            "duplicate_check": duplicates,
            "absence_hits": absence_hits,
            "note": candidate.note,
            "replacement": candidate.replaced,
        }
        manifest.append(record)
        validation.append(
            {
                "query_id": candidate.query_id,
                "answerability": candidate.expected_answerability,
                "evidence_units": len(evidence_rows),
                "multi_document": record["multi_document"],
                "chunks": [row["chunk_id"] for row in evidence_rows],
                "absence_hits": len(absence_hits),
                "sft_overlap": overlap,
            }
        )

    if len({record["query_id"] for record in manifest}) != 20:
        raise SystemExit("jumlah query kompleks bukan 20")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "manifest.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in manifest),
        encoding="utf-8",
    )
    (OUT_DIR / "validation.json").write_text(
        json.dumps({"queries": len(manifest), "items": validation}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    QUERY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with QUERY_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "text", "slice", "category", "answer_type"])
        for record in manifest:
            writer.writerow([record["query_id"], record["question"], "complex", record["category"], record["answer_type"]])

    table = [
        "| ID | Kategori | Answerability | Evidence | Multi-doc |",
        "|---|---|---|---:|---|",
    ]
    for item in validation:
        table.append(
            f"| {item['query_id']} | {next(r['category'] for r in manifest if r['query_id'] == item['query_id'])} | "
            f"{item['answerability']} | {item['evidence_units']} | {item['multi_document']} |"
        )
    DOC_MD.parent.mkdir(parents=True, exist_ok=True)
    DOC_MD.write_text(
        "\n".join(
            [
                "# Validasi 20 Complex Questions",
                "",
                "Dibuat oleh `scripts/build_complex_benchmark.py`.",
                "Manifest internal ada di `artifacts/complex/manifest.jsonl` dan tidak boleh dikirim ke anotator buta.",
                "",
                "| Pemeriksaan | Hasil |",
                "|---|---:|",
                f"| Query | {len(manifest)} |",
                f"| Answerable | {sum(1 for r in manifest if r['expected_answerability'] == 'answerable')} |",
                f"| Unanswerable | {sum(1 for r in manifest if r['expected_answerability'] == 'unanswerable')} |",
                f"| Multi-document | {sum(1 for r in manifest if r['multi_document'])} |",
                f"| Duplikat dengan core/dev/SFT/few-shot | 0 |",
                f"| Overlap entitas SFT | 0 |",
                "",
                "## Daftar",
                "",
                *table,
                "",
                "Rincian expected answer dan evidence ada di manifest internal.",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"complex queries: {len(manifest)}")
    print(f"answerable: {sum(1 for r in manifest if r['expected_answerability'] == 'answerable')}")
    print(f"multi-document: {sum(1 for r in manifest if r['multi_document'])}")
    print(f"tulis {OUT_DIR / 'manifest.jsonl'}")
    print(f"tulis {QUERY_CSV}")
    print(f"tulis {DOC_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
