"""SFT v2: RAFT-inspired, entity-disjoint, multi-fact supervised data.

The v1 pilot mixed validation evidence into training distractors and rendered
second-stage evolution claims that its evidence did not support. v2 splits the
entity pool before building items, draws distractors only from the same split,
and binds every evolution target to an explicit method and condition.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pyarrow.parquet as pq

from pokerag.core.hashing import sha256_file, sha256_json, sha256_text
from pokerag.core.jsonl import read_jsonl, write_json, write_jsonl
from pokerag.llm.prompts import PromptSet, load_prompt_set, render_system, render_user
from pokerag.retrieval.types import Hit
from pokerag.sft import facts as F
from pokerag.sft import facts_v2 as F2
from pokerag.sft.leak import MAX_COMMON_CHARS, NGRAM, check_text, normalise

VERSION = "sft-v2"
VARIANTS = ("clean", "hard", "abstain")
ABSTAIN = "Not enough evidence in the corpus."
SINGLE_KINDS = (F.TYPE, F.CATCH_RATE, F.EGG_GROUP, F.EVOLUTION)
MULTI_CATEGORIES = ("catch_compare", "type_compare", "egg_compare", "evolution_type")


@dataclass(frozen=True)
class Candidate:
    entity: str
    kind: str
    fact: F.Fact
    text: str
    heading: str
    question: str
    answer_template: str

    @property
    def doc_id(self) -> str:
        return self.fact.doc_id

    @property
    def revid(self) -> int:
        return self.fact.revid


@dataclass(frozen=True)
class ItemV2:
    item_id: str
    split: str
    category: str
    entities: tuple[str, ...]
    question: str
    supporting: tuple[Candidate, ...]
    answer_template: str
    components: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "split": self.split,
            "category": self.category,
            "entities": list(self.entities),
            "question": self.question,
            "supporting_evidence": [
                {
                    "entity": unit.entity,
                    "kind": unit.kind,
                    "doc_id": unit.doc_id,
                    "revid": unit.revid,
                    "heading": [unit.heading],
                    "text": unit.text,
                    "values": list(unit.fact.values),
                }
                for unit in self.supporting
            ],
            "answer_template": self.answer_template,
            "required_components": list(self.components),
        }


@dataclass(frozen=True)
class ExampleV2:
    example_id: str
    item: ItemV2
    variant: str
    evidence: tuple[tuple[str, str, str], ...]
    target: dict
    supporting_positions: tuple[int, ...]

    @property
    def abstain(self) -> bool:
        return bool(self.target["abstain"])

    @property
    def item_id(self) -> str:
        return self.item.item_id

    @property
    def split(self) -> str:
        return self.item.split

    def messages(self, prompt_set: PromptSet) -> list[dict]:
        hits = [
            Hit(
                chunk_id=f"sft2-{index}",
                score=0.0,
                rank=index,
                source="sft-v2",
                doc_id=doc_id,
                text=text,
                heading_path=[heading] if heading else [],
                char_start=0,
                char_end=len(text),
                url="",
            )
            for index, (doc_id, heading, text) in enumerate(self.evidence, start=1)
        ]
        return [
            {"role": "system", "content": render_system(prompt_set)},
            {"role": "user", "content": render_user(prompt_set, self.item.question, hits)},
            {
                "role": "assistant",
                "content": json.dumps(self.target, ensure_ascii=False, sort_keys=True),
            },
        ]

    def as_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "item_id": self.item.item_id,
            "split": self.item.split,
            "category": self.item.category,
            "variant": self.variant,
            "question": self.item.question,
            "evidence": [
                {"doc_id": doc_id, "heading": heading, "text": text}
                for doc_id, heading, text in self.evidence
            ],
            "target": self.target,
            "supporting_positions": list(self.supporting_positions),
            "required_components": list(self.item.components),
        }


def _rng(*parts: object) -> random.Random:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _article(word: str) -> str:
    return "an" if word[:1].upper() in "AEIOU" else "a"


def _types_text(types: Sequence[str]) -> str:
    return " and ".join(types)


def _type_possession(entity: str, types: Sequence[str]) -> str:
    return f"{entity} has the {_types_text(types)} type{'s' if len(types) > 1 else ''}"


def render_text(fact: F.Fact) -> str:
    if fact.kind == F.TYPE:
        return f"{fact.entity} carries the {_types_text(fact.values)} type{'s' if len(fact.values) > 1 else ''}."
    if fact.kind == F.CATCH_RATE:
        value, percent = fact.values
        return f"The recorded catch rate for {fact.entity} is {value} ({percent}%)."
    if fact.kind == F.EGG_GROUP:
        groups = fact.values
        if len(groups) == 1:
            return f"The egg group recorded for {fact.entity} is {groups[0]}."
        return f"The egg groups recorded for {fact.entity} are {_types_text(groups)}."
    if fact.kind == F.EVOLUTION:
        target, method, condition = fact.values
        if method == "level":
            return f"{fact.entity} becomes {target} at level {condition}."
        if method == "item":
            return f"{fact.entity} becomes {target} when a {condition} is used."
        if method == "friendship":
            return f"{fact.entity} becomes {target} through high friendship."
        if method == "trade":
            return f"{fact.entity} becomes {target} through trading."
    raise ValueError(f"unknown fact kind: {fact.kind}")


def single_question(fact: F.Fact, index: int) -> str:
    if fact.kind == F.TYPE:
        return ("What type is {entity}?", "Which types does {entity} have?")[index % 2].format(entity=fact.entity)
    if fact.kind == F.CATCH_RATE:
        return "What is the catch rate of {entity}?".format(entity=fact.entity)
    if fact.kind == F.EGG_GROUP:
        return "Which egg groups does {entity} belong to?".format(entity=fact.entity)
    if fact.kind == F.EVOLUTION:
        return "What does {entity} evolve into, and under what condition?".format(entity=fact.entity)
    raise ValueError(fact.kind)


def single_answer_template(fact: F.Fact) -> tuple[str, tuple[str, ...]]:
    if fact.kind == F.TYPE:
        return f"{fact.entity} has the {_types_text(fact.values)} type{'s' if len(fact.values) > 1 else ''} [{{1}}].", tuple(fact.values)
    if fact.kind == F.CATCH_RATE:
        value, percent = fact.values
        return f"The catch rate of {fact.entity} is {value} ({percent}%) [{{1}}].", (value, percent)
    if fact.kind == F.EGG_GROUP:
        groups = fact.values
        if len(groups) == 1:
            return f"{fact.entity} has the {groups[0]} egg group [{{1}}].", tuple(groups)
        return f"{fact.entity} has the {_types_text(groups)} egg groups [{{1}}].", tuple(groups)
    if fact.kind == F.EVOLUTION:
        target, method, condition = fact.values
        if method == "level":
            sentence = f"{fact.entity} becomes {target} at level {condition} [{{1}}]."
        elif method == "item":
            sentence = f"{fact.entity} becomes {target} when a {condition} is used [{{1}}]."
        elif method == "friendship":
            sentence = f"{fact.entity} becomes {target} through high friendship [{{1}}]."
        else:
            sentence = f"{fact.entity} becomes {target} through trading [{{1}}]."
        return sentence, (target, condition) if condition else (target,)
    raise ValueError(fact.kind)


def _fact_entities(fact: F.Fact) -> tuple[str, ...]:
    if fact.kind == F.EVOLUTION:
        return (fact.entity, fact.values[0])
    return (fact.entity,)


def _candidate(entity: str, fact: F.Fact, index: int) -> Candidate:
    question = single_question(fact, index)
    template, _ = single_answer_template(fact)
    return Candidate(entity, fact.kind, fact, render_text(fact), fact.locator, question, template)


def _load_corpus(root: Path):
    documents = pq.read_table(root / "documents.parquet").to_pylist()
    chunks: dict[str, list[tuple[list[str], str]]] = defaultdict(list)
    for row in pq.read_table(root / "chunks" / "heading.parquet").to_pylist():
        chunks[row["doc_id"]].append((json.loads(row["heading_path"]), row["text"] or ""))
    return documents, chunks


def _benchmark_entities(
    queries_path: Path, complex_manifest: Path, dev_path: Path, entity_names: Sequence[str]
) -> tuple[set[str], set[str]]:
    import csv

    banned_entities: set[str] = set()
    banned_docs: set[str] = set()
    known = sorted(entity_names, key=len, reverse=True)
    if queries_path.exists():
        for row in csv.DictReader(queries_path.open(encoding="utf-8", newline="")):
            for name in (row.get("entity") or "").split(";"):
                if name.strip():
                    banned_entities.add(name.strip())
            if row.get("expected_doc"):
                banned_docs.add(row["expected_doc"].strip())
    if complex_manifest.exists():
        for line in complex_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            banned_entities.update(record.get("entities") or [])
            for evidence in record.get("candidate_supporting_evidence") or []:
                if evidence.get("doc_id"):
                    banned_docs.add(str(evidence["doc_id"]))
    if dev_path.exists():
        for row in read_jsonl(dev_path):
            if row.get("doc_id"):
                banned_docs.add(str(row["doc_id"]))
            folded = normalise(str(row.get("query") or ""))
            for name in known:
                if re.search(rf"\b{re.escape(normalise(name))}\b", folded):
                    banned_entities.add(name)
    return banned_entities, banned_docs


def collect_candidates(
    documents: Sequence[dict], chunks: Mapping[str, list[tuple[list[str], str]]],
    banned: set[str], banned_docs: set[str], seed: int,
) -> tuple[dict[str, dict[str, F.Fact]], dict[str, str]]:
    titles = {F.entity_from_title(doc["title"]): doc["doc_id"] for doc in documents}
    banned_norm = {normalise(name) for name in banned}
    by_entity: dict[str, dict[str, F.Fact]] = {}
    for doc in documents:
        entity = F.entity_from_title(doc["title"])
        if normalise(entity) in banned_norm or doc["doc_id"] in banned_docs:
            continue
        facts = F2.extract(entity, doc["doc_id"], int(doc.get("revid") or 0), chunks.get(doc["doc_id"], []))
        selected: dict[str, F.Fact] = {}
        for fact in facts:
            if fact.kind == F.EVOLUTION:
                target, method, condition = fact.values
                if target not in titles or normalise(target) in banned_norm:
                    continue
            selected[fact.kind] = fact
        if selected:
            by_entity[entity] = selected
    return by_entity, titles


def _sort_key(seed: int, entity: str, kind: str) -> str:
    return sha256_text(f"{seed}|{entity}|{kind}")


def _pick(candidates: Sequence[Candidate], count: int, used: set[str]) -> list[Candidate]:
    picked: list[Candidate] = []
    for candidate in candidates:
        if candidate.entity in used:
            continue
        picked.append(candidate)
        used.add(candidate.entity)
        if len(picked) == count:
            break
    return picked


def _multi_catch(a: Candidate, b: Candidate) -> ItemV2:
    av, ap = a.fact.values; bv, bp = b.fact.values
    if int(av) == int(bv):
        raise ValueError("equal catch rates")
    high, low = (a, b) if int(av) > int(bv) else (b, a)
    diff = abs(int(av) - int(bv))
    template = (
        f"The recorded catch rate for {a.entity} is {av} [{{1}}], while {b.entity}'s is {bv} [{{2}}]. "
        f"{high.entity} is higher by {diff} [{{1}}][{{2}}]."
    )
    return ItemV2("", "", "catch_compare", (a.entity, b.entity),
                  f"Which has the higher catch rate, {a.entity} or {b.entity}, and by how many?",
                  (a, b), template, (av, bv, str(diff)))


def _multi_type(a: Candidate, b: Candidate) -> ItemV2:
    shared = [t for t in a.fact.values if t in b.fact.values]
    if shared:
        tail = f"They share {', '.join(shared)} [{{1}}][{{2}}]."
    else:
        tail = "They share no type [{1}][{2}]."
    template = (
        f"{_type_possession(a.entity, a.fact.values)} [{{1}}], and "
        f"{_type_possession(b.entity, b.fact.values)} [{{2}}]. {tail}"
    )
    return ItemV2("", "", "type_compare", (a.entity, b.entity),
                  f"Do {a.entity} and {b.entity} share a type? List their types.",
                  (a, b), template, tuple(a.fact.values) + tuple(b.fact.values) + tuple(shared))


def _multi_egg(a: Candidate, b: Candidate) -> ItemV2:
    shared = [g for g in a.fact.values if g in b.fact.values]
    if shared:
        tail = f"They share {', '.join(shared)} [{{1}}][{{2}}]."
    else:
        tail = "They share no egg group [{1}][{2}]."
    a_groups = a.fact.values
    b_groups = b.fact.values
    a_text = (f"{a.entity}'s egg group is {a_groups[0]}" if len(a_groups) == 1
              else f"{a.entity}'s egg groups are {' and '.join(a_groups)}")
    b_text = (f"{b.entity}'s egg group is {b_groups[0]}" if len(b_groups) == 1
              else f"{b.entity}'s egg groups are {' and '.join(b_groups)}")
    template = f"{a_text} [{{1}}], and {b_text} [{{2}}]. {tail}"
    return ItemV2("", "", "egg_compare", (a.entity, b.entity),
                  f"Which egg groups do {a.entity} and {b.entity} share?",
                  (a, b), template, tuple(a.fact.values) + tuple(b.fact.values) + tuple(shared))


def _multi_evolution(source: Candidate, target: Candidate) -> ItemV2:
    target_name, method, condition = source.fact.values
    if method == "level":
        first = f"{source.entity} becomes {target_name} at level {condition} [{{1}}]"
    elif method == "item":
        first = f"{source.entity} becomes {target_name} when a {condition} is used [{{1}}]"
    elif method == "friendship":
        first = f"{source.entity} becomes {target_name} through high friendship [{{1}}]"
    else:
        first = f"{source.entity} becomes {target_name} through trading [{{1}}]"
    template = f"{first}, and {_type_possession(target_name, target.fact.values)} [{{2}}]."
    return ItemV2("", "", "evolution_type", (source.entity, target.entity),
                  f"What does {source.entity} evolve into, under what condition, and what type does its evolved form have?",
                  (source, target), template, ((target_name, condition) if condition else (target_name,)) + tuple(target.fact.values))


def _multi_item(category: str, left: Candidate, right: Candidate) -> ItemV2:
    if category == "catch_compare":
        return _multi_catch(left, right)
    if category == "type_compare":
        return _multi_type(left, right)
    if category == "egg_compare":
        return _multi_egg(left, right)
    return _multi_evolution(left, right)


def _select_singles(
    candidates: list[Candidate], seed: int, val_counts: Mapping[str, int], train_counts: Mapping[str, int]
) -> tuple[list[ItemV2], list[ItemV2], set[str]]:
    by_kind: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        if candidate.kind in SINGLE_KINDS:
            by_kind[candidate.kind].append(candidate)
    used: set[str] = set()
    val: list[ItemV2] = []
    for kind, count in val_counts.items():
        ordered = sorted(by_kind[kind], key=lambda c: _sort_key(seed, c.entity, c.kind))
        for candidate in _pick(ordered, count, used):
            template, components = single_answer_template(candidate.fact)
            val.append(ItemV2("", "val", f"single_{kind}", _fact_entities(candidate.fact), candidate.question,
                              (candidate,), template, components))
    val_entities = set(used)
    for item in val:
        for unit in item.supporting:
            if unit.kind == F.EVOLUTION:
                val_entities.add(unit.fact.values[0])
    used |= val_entities
    train: list[ItemV2] = []
    for kind, count in train_counts.items():
        ordered = sorted(by_kind[kind], key=lambda c: _sort_key(seed, c.entity, c.kind))
        ordered = [
            candidate for candidate in ordered
            if not any(entity in val_entities for entity in _fact_entities(candidate.fact))
        ]
        for candidate in _pick(ordered, count, used):
            template, components = single_answer_template(candidate.fact)
            train.append(ItemV2("", "train", f"single_{kind}", _fact_entities(candidate.fact), candidate.question,
                                (candidate,), template, components))
    return train, val, val_entities


def _select_multi(
    all_candidates: list[Candidate], train_pool: list[Candidate], val_pool: list[Candidate],
    seed: int, train_counts: Mapping[str, int], val_counts: Mapping[str, int],
) -> tuple[list[ItemV2], list[ItemV2], set[str]]:
    def by_kind(pool: Sequence[Candidate], kind: str) -> list[Candidate]:
        return sorted([c for c in pool if c.kind == kind], key=lambda c: _sort_key(seed, c.entity, c.kind))

    def make(category: str, pool: Sequence[Candidate], count: int) -> list[ItemV2]:
        made: list[ItemV2] = []
        kind = {
            "catch_compare": F.CATCH_RATE,
            "type_compare": F.TYPE,
            "egg_compare": F.EGG_GROUP,
        }.get(category)
        if category == "evolution_type":
            sources = by_kind(pool, F.EVOLUTION)
            types = {c.entity: c for c in by_kind(pool, F.TYPE)}
            for source in sources:
                target_name = source.fact.values[0]
                target = types.get(target_name)
                if target and target.entity != source.entity:
                    made.append(_multi_item(category, source, target))
                if len(made) == count:
                    break
            return made
        ordered = by_kind(pool, kind or "")
        for index in range(0, len(ordered) - 1, 2):
            if kind == F.CATCH_RATE and ordered[index].fact.values[0] == ordered[index + 1].fact.values[0]:
                continue
            made.append(_multi_item(category, ordered[index], ordered[index + 1]))
            if len(made) == count:
                break
        return made

    train: list[ItemV2] = []
    val: list[ItemV2] = []
    for category, count in train_counts.items():
        train.extend(make(category, train_pool, count))
    for category, count in val_counts.items():
        val.extend(make(category, val_pool, count))
    for item in train:
        object.__setattr__(item, "split", "train")
    for item in val:
        object.__setattr__(item, "split", "val")
    return train, val, set()


def _easy_distractors(item: ItemV2, pool: Sequence[Candidate], count: int, rng: random.Random) -> list[Candidate]:
    used = {unit.entity for unit in item.supporting}
    options = [c for c in pool if c.entity not in used and c.kind not in {u.kind for u in item.supporting}]
    if len(options) < count:
        options += [c for c in pool if c.entity not in used and c not in options]
    rng.shuffle(options)
    return options[:count]


def _hard_distractors(item: ItemV2, pool: Sequence[Candidate], count: int, rng: random.Random) -> list[Candidate]:
    support = item.supporting[0]
    used = {unit.entity for unit in item.supporting}
    options = [c for c in pool if c.kind == support.kind and c.entity not in used]
    def score(c: Candidate) -> tuple[int, int]:
        same = len(set(c.fact.values) & set(support.fact.values))
        return (same, 0)
    options.sort(key=lambda c: (score(c), _sort_key(0, c.entity, c.kind)), reverse=True)
    rng.shuffle(options[: max(4, count * 2)])
    return options[:count]


def _make_example(item: ItemV2, variant: str, pool: Sequence[Candidate], seed: int) -> ExampleV2:
    rng = _rng(seed, item.item_id, variant)
    support = list(item.supporting)
    if variant == "clean":
        members = support + _easy_distractors(item, pool, 3 - len(support), rng)
    elif variant == "hard":
        members = support + _hard_distractors(item, pool, 3 - len(support), rng)
    else:
        keep = support[:1] if len(support) == 2 else []
        members = keep + _hard_distractors(item, pool, 3 - len(keep), rng)
    members = list(dict.fromkeys(members))
    if len(members) < 3:
        extras = [c for c in pool if c.entity not in {m.entity for m in members}]
        rng.shuffle(extras)
        members.extend(extras[: 3 - len(members)])
    rng.shuffle(members)
    evidence = tuple((c.doc_id, c.heading, c.text) for c in members)
    if variant == "abstain":
        target = {"answer": ABSTAIN, "citations": [], "abstain": True}
        positions: tuple[int, ...] = ()
    else:
        # Placeholder {1} belongs to support[0], {2} to support[1], regardless
        # of where shuffling placed them in the evidence list.
        positions = tuple(members.index(unit) + 1 for unit in support)
        answer = item.answer_template
        for slot, position in enumerate(positions, start=1):
            answer = answer.replace(f"{{{slot}}}", str(position))
        target = {"answer": answer, "citations": sorted(set(positions)), "abstain": False}
    return ExampleV2(
        example_id=f"{item.item_id}-{variant}",
        item=item,
        variant=variant,
        evidence=evidence,
        target=target,
        supporting_positions=positions,
    )


def build(
    corpus: Path, queries: Path, dev: Path, complex_manifest: Path, out: Path, seed: int = 7,
    system_prompt: Path = Path("configs/prompts/grounded_system.txt"),
    user_prompt: Path = Path("configs/prompts/grounded_user.txt"),
    max_seq: int = 1024,
) -> dict:
    documents, chunks = _load_corpus(corpus)
    names = [F.entity_from_title(doc["title"]) for doc in documents]
    banned, banned_docs = _benchmark_entities(queries, complex_manifest, dev, names)
    by_entity, _ = collect_candidates(documents, chunks, banned, banned_docs, seed)
    candidates = [
        _candidate(entity, fact, index)
        for index, (entity, facts) in enumerate(sorted(by_entity.items()))
        for kind, fact in sorted(facts.items())
        if kind in SINGLE_KINDS
    ]
    val_counts = {F.TYPE: 3, F.CATCH_RATE: 3, F.EGG_GROUP: 3, F.EVOLUTION: 4}
    train_counts = {F.TYPE: 17, F.CATCH_RATE: 17, F.EGG_GROUP: 17, F.EVOLUTION: 16}
    train_singles, val_singles, val_entities = _select_singles(candidates, seed, val_counts, train_counts)
    # Add target entities needed by val evolution-type items.
    val_pool = [c for c in candidates if c.entity in val_entities]
    types = {c.entity: c for c in candidates if c.kind == F.TYPE}
    for source in [c for c in val_pool if c.kind == F.EVOLUTION]:
        target = source.fact.values[0]
        if target in types and target not in val_entities:
            val_entities.add(target)
    def touches_val(candidate: Candidate) -> bool:
        return any(entity in val_entities for entity in _fact_entities(candidate.fact))

    train_pool = [c for c in candidates if not touches_val(c)]
    val_pool = [c for c in candidates if c.entity in val_entities]
    multi_train, multi_val, _ = _select_multi(
        candidates, train_pool, val_pool, seed,
        {category: 4 for category in MULTI_CATEGORIES},
        {category: 1 for category in MULTI_CATEGORIES},
    )
    train_items = train_singles + multi_train
    val_items = val_singles + multi_val
    for index, item in enumerate(train_items, start=1):
        object.__setattr__(item, "item_id", f"sftv2-{index:04d}")
    for index, item in enumerate(val_items, start=len(train_items) + 1):
        object.__setattr__(item, "item_id", f"sftv2-{index:04d}")
    train_examples: list[ExampleV2] = []
    val_examples: list[ExampleV2] = []
    for item in train_items:
        for variant in VARIANTS:
            train_examples.append(_make_example(item, variant, train_pool, seed))
    for item in val_items:
        for variant in VARIANTS:
            val_examples.append(_make_example(item, variant, val_pool, seed))
    if len(train_items) + len(val_items) != 100:
        raise SystemExit(f"items {len(train_items) + len(val_items)} != 100")
    if sum(1 for i in train_items + val_items if i.category.startswith("single_")) != 80:
        raise SystemExit("single count != 80")
    if sum(1 for i in train_items + val_items if not i.category.startswith("single_")) != 20:
        raise SystemExit("multi count != 20")
    if len(train_examples) + len(val_examples) != 300:
        raise SystemExit("examples != 300")
    out.mkdir(parents=True, exist_ok=True)
    prompt_set = load_prompt_set(system_prompt, user_prompt)
    write_jsonl(out / "items.jsonl", [item.as_dict() for item in train_items + val_items])
    write_jsonl(out / "train.jsonl", [{"item_id": e.item.item_id, "example_id": e.example_id, "variant": e.variant,
                                       "messages": e.messages(prompt_set)} for e in train_examples])
    write_jsonl(out / "val.jsonl", [{"item_id": e.item.item_id, "example_id": e.example_id, "variant": e.variant,
                                     "messages": e.messages(prompt_set)} for e in val_examples])
    write_jsonl(out / "examples.jsonl", [e.as_dict() for e in train_examples + val_examples])
    validation = validate_dataset(
        train_items + val_items, train_examples, val_examples, prompt_set, documents, chunks, banned,
        max_seq=max_seq,
    )
    write_json(out / "validation.json", validation)
    reviewer = reviewer_payload(train_items + val_items, train_examples + val_examples, documents)
    write_json(out / "reviewer.json", reviewer)
    manifest = {
        "format": VERSION, "seed": seed,
        "n_items": 100, "n_examples": {"train": len(train_examples), "val": len(val_examples)},
        "counts_by_category": dict(Counter(i.category for i in train_items + val_items)),
        "counts_by_variant": dict(Counter(e.variant for e in train_examples + val_examples)),
        "train_items": [i.item_id for i in train_items],
        "val_items": [i.item_id for i in val_items],
        "corpus": {"documents_sha256": sha256_file(corpus / "documents.parquet"),
                   "chunks_sha256": sha256_file(corpus / "chunks" / "heading.parquet")},
        "extraction": {
            "module": "pokerag.sft.facts_v2",
            "policy": "one direct evolution edge; regional, branching, and other-subject clauses skipped",
        },
        "benchmark": {
            "queries": str(queries), "queries_sha256": sha256_file(queries) if queries.exists() else None,
            "complex_manifest": str(complex_manifest), "complex_manifest_sha256": sha256_file(complex_manifest) if complex_manifest.exists() else None,
            "dev_qrels": str(dev), "dev_qrels_sha256": sha256_file(dev) if dev.exists() else None,
        },
        "excluded_entities_sha256": sha256_text("\n".join(sorted(banned))),
        "items_sha256": sha256_json([i.as_dict() for i in train_items + val_items]),
        "train_sha256": sha256_file(out / "train.jsonl"),
        "val_sha256": sha256_file(out / "val.jsonl"),
        "prompt_version": prompt_set.version,
        "validation": {"ok": validation["ok"], "n_errors": validation["n_errors"],
                        "copied_examples": len(validation["copied_examples"]),
                        "truncated_examples": len(validation["truncated_examples"])},
        "reviewer_payload_sha256": sha256_json(reviewer),
        "reviewer_task_sha": task_sha_fnv(reviewer),
        "human_review_status": "pending",
        "licensing_approval_status": "pending lecturer confirmation for fact-derived data",
    }
    write_json(out / "manifest.json", manifest)
    if not validation["ok"]:
        raise SystemExit(f"SFT v2 gates failed: {validation['errors'][:5]}")
    return {"manifest": manifest, "train": train_examples, "val": val_examples, "items": train_items + val_items,
            "banned": banned, "prompt_set": prompt_set, "validation": validation, "reviewer": reviewer}


def validate_dataset(
    items: Sequence[ItemV2],
    train_examples: Sequence[ExampleV2],
    val_examples: Sequence[ExampleV2],
    prompt_set: PromptSet,
    documents: Sequence[dict],
    chunks: Mapping[str, list[tuple[list[str], str]]],
    banned_entities: set[str],
    max_seq: int = 1024,
) -> dict:
    errors: list[str] = []
    doc_entity = {doc["doc_id"]: F.entity_from_title(doc["title"]) for doc in documents}
    entity_names = sorted(set(doc_entity.values()), key=len, reverse=True)
    item_by_id = {item.item_id: item for item in items}
    val_entities: set[str] = set()
    train_entities: set[str] = set()
    for item in items:
        target = val_entities if item.split == "val" else train_entities
        target.update(item.entities)
        target.update(unit.entity for unit in item.supporting)
    if val_entities & train_entities:
        errors.append(f"entity split overlap: {sorted(val_entities & train_entities)[:5]}")

    if len(items) != 100:
        errors.append(f"items {len(items)} != 100")
    if sum(1 for item in items if item.category.startswith("single_")) != 80:
        errors.append("single items != 80")
    if sum(1 for item in items if not item.category.startswith("single_")) != 20:
        errors.append("multi items != 20")
    if len(train_examples) + len(val_examples) != 300:
        errors.append("examples != 300")
    for variant in VARIANTS:
        if sum(1 for example in train_examples + val_examples if example.variant == variant) != 100:
            errors.append(f"variant {variant} != 100")

    seen_messages: set[str] = set()
    copied: list[str] = []
    long_examples: list[str] = []
    tokenizer = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        )
    except Exception:
        tokenizer = None
        errors.append("tokenizer unavailable; truncation not checked")
    for example in train_examples + val_examples:
        item = item_by_id[example.item_id]
        target = example.target
        if set(target) != {"answer", "citations", "abstain"}:
            errors.append(f"{example.example_id}: target schema")
        if not isinstance(target["answer"], str) or not isinstance(target["citations"], list) or not isinstance(target["abstain"], bool):
            errors.append(f"{example.example_id}: target types")
        citations = target["citations"]
        if any(not isinstance(value, int) or not 1 <= value <= len(example.evidence) for value in citations):
            errors.append(f"{example.example_id}: citation range")
        if len(example.evidence) != 3:
            errors.append(f"{example.example_id}: evidence count {len(example.evidence)}")
        support_texts = {unit.text for unit in item.supporting}
        if not target["abstain"]:
            for sentence in re.split(r"(?<=[.!?])\s+", target["answer"]):
                if sentence.strip() and not re.search(r"\[\d+\]", sentence):
                    errors.append(f"{example.example_id}: uncited sentence")
            for index, unit in enumerate(item.supporting):
                position = example.supporting_positions[index]
                sentences = re.split(r"(?<=[.!?])\s+", target["answer"])
                bound = any(
                    unit.entity in sentence
                    and any(value in sentence for value in unit.fact.values)
                    and f"[{position}]" in sentence
                    for sentence in sentences
                )
                if not bound:
                    errors.append(f"{example.example_id}: claim citation binding {unit.entity}")
        if target["abstain"]:
            if normalise(target["answer"]) != normalise(ABSTAIN):
                errors.append(f"{example.example_id}: non-canonical abstain")
            present = sum(1 for _, _, text in example.evidence if text in support_texts)
            expected = 0 if item.category.startswith("single_") else 1
            if present != expected:
                errors.append(f"{example.example_id}: abstain support count {present} != {expected}")
        else:
            if citations != sorted(set(example.supporting_positions)):
                errors.append(f"{example.example_id}: citations != supporting positions")
            for position in citations:
                if example.evidence[position - 1][2] not in support_texts:
                    errors.append(f"{example.example_id}: citation points to distractor")
            if len(citations) != len(item.supporting):
                errors.append(f"{example.example_id}: missing supporting citation")
            for component in item.components:
                if component.casefold() not in target["answer"].casefold():
                    errors.append(f"{example.example_id}: component {component!r} missing")
        other_split = train_entities if example.item.split == "val" else val_entities
        full_text = " ".join(
            [example.item.question]
            + [text for _, _, text in example.evidence]
            + [target["answer"]]
        ).casefold()
        for entity in entity_names:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(entity.casefold())}(?![A-Za-z0-9])"
            if entity in other_split and re.search(pattern, full_text):
                errors.append(f"{example.example_id}: cross-split mention {entity}")
            if entity in banned_entities and re.search(pattern, full_text):
                errors.append(f"{example.example_id}: benchmark mention {entity}")
        for doc_id, _, text in example.evidence:
            entity = doc_entity.get(doc_id, "")
            if entity in banned_entities:
                errors.append(f"{example.example_id}: benchmark entity {entity}")
            if entity in other_split:
                errors.append(f"{example.example_id}: cross-split entity {entity}")
            probe = check_text(text, chunks.get(doc_id, []))
            if probe.copied:
                copied.append(example.example_id)
        messages = example.messages(prompt_set)
        serialised = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if serialised in seen_messages:
            errors.append(f"{example.example_id}: duplicate messages")
        seen_messages.add(serialised)
        if messages[2]["content"] != json.dumps(target, ensure_ascii=False, sort_keys=True):
            errors.append(f"{example.example_id}: serving target mismatch")
        if "[1]" not in messages[1]["content"]:
            errors.append(f"{example.example_id}: no numbered evidence")
        if tokenizer is not None:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            length = len(tokenizer(prompt, return_tensors=None)["input_ids"])
            if length > max_seq:
                long_examples.append(f"{example.example_id}:{length}")

    return {
        "ok": not errors and not copied and not long_examples,
        "errors": errors[:50],
        "n_errors": len(errors),
        "copied_examples": sorted(set(copied))[:20],
        "truncated_examples": long_examples[:20],
        "n_train": len(train_examples),
        "n_val": len(val_examples),
        "val_entities": sorted(val_entities),
        "train_entities": len(train_entities),
    }


def reviewer_payload(
    items: Sequence[ItemV2], examples: Sequence[ExampleV2], documents: Sequence[dict]
) -> dict:
    titles = {doc["doc_id"]: doc["title"] for doc in documents}
    revids = {doc["doc_id"]: int(doc.get("revid") or 0) for doc in documents}
    by_item: dict[str, list[ExampleV2]] = defaultdict(list)
    for example in examples:
        by_item[example.item_id].append(example)
    single = [item for item in sorted(items, key=lambda i: i.item_id) if item.category.startswith("single_")]
    multi = [item for item in sorted(items, key=lambda i: i.item_id) if not item.category.startswith("single_")]
    selected: list[ItemV2] = list(multi)
    quotas = {"single_type": 8, "single_catch_rate": 8, "single_egg_group": 7, "single_evolution": 7}
    for category, quota in quotas.items():
        pool = [item for item in single if item.category == category]
        pool.sort(key=lambda item: (item.split, item.item_id))
        selected.extend(pool[:quota])
    if len(selected) != 50:
        selected = (multi + single)[:50]
    tasks = []
    for item in sorted(selected, key=lambda i: i.item_id):
        for example in sorted(by_item[item.item_id], key=lambda e: e.variant):
            primary = item.supporting[0]
            tasks.append(
                {
                    "task_id": example.example_id,
                    "item_id": item.item_id,
                    "variant": example.variant,
                    "split": item.split,
                    "category": item.category,
                    "question": item.question,
                    "evidence": [
                        {
                            "doc_id": doc_id,
                            "revid": revids.get(doc_id, 0),
                            "title": titles.get(doc_id, doc_id),
                            "heading": [heading] if heading else [],
                            "text": text,
                        }
                        for doc_id, heading, text in example.evidence
                    ],
                    "target": json.dumps(example.target, ensure_ascii=False, sort_keys=True),
                    "provenance": {
                        "doc_id": primary.doc_id,
                        "revid": primary.revid,
                        "locator": primary.heading,
                        "values": list(primary.fact.values),
                        "facts": [
                            {
                                "entity": unit.entity,
                                "kind": unit.kind,
                                "doc_id": unit.doc_id,
                                "revid": unit.revid,
                                "locator": unit.heading,
                                "values": list(unit.fact.values),
                                "text": unit.text,
                            }
                            for unit in item.supporting
                        ],
                    },
                }
            )
    return {"kind": "sft", "version": VERSION, "tasks": tasks}


def load_dataset(out: Path) -> tuple[list[ItemV2], list[ExampleV2], list[ExampleV2]]:
    items: dict[str, ItemV2] = {}
    for row in read_jsonl(out / "items.jsonl"):
        supporting = []
        for unit in row["supporting_evidence"]:
            fact = F.Fact(
                unit["kind"],
                unit["entity"],
                unit["doc_id"],
                int(unit["revid"]),
                unit.get("heading", ["Lead"])[0] if unit.get("heading") else "Lead",
                tuple(unit["values"]),
            )
            supporting.append(
                Candidate(unit["entity"], unit["kind"], fact, unit["text"],
                          fact.locator, "", row["answer_template"])
            )
        items[row["item_id"]] = ItemV2(
            row["item_id"], row["split"], row["category"], tuple(row["entities"]),
            row["question"], tuple(supporting), row["answer_template"],
            tuple(row.get("required_components") or []),
        )
    examples: list[ExampleV2] = []
    for row in read_jsonl(out / "examples.jsonl"):
        item = items[row["item_id"]]
        examples.append(
            ExampleV2(
                row["example_id"], item, row["variant"],
                tuple(
                    (
                        e["doc_id"],
                        (e.get("heading")[0] if isinstance(e.get("heading"), list) and e.get("heading") else e.get("heading") or ""),
                        e["text"],
                    )
                    for e in row["evidence"]
                ),
                row["target"], tuple(row.get("supporting_positions") or ()),
            )
        )
    train = [e for e in examples if e.split == "train"]
    val = [e for e in examples if e.split == "val"]
    return list(items.values()), train, val


def check(
    out: Path, corpus: Path, queries: Path, dev: Path, complex_manifest: Path,
    system_prompt: Path, user_prompt: Path,
) -> dict:
    documents, chunks = _load_corpus(corpus)
    names = [F.entity_from_title(doc["title"]) for doc in documents]
    banned, banned_docs = _benchmark_entities(queries, complex_manifest, dev, names)
    items, train, val = load_dataset(out)
    prompt_set = load_prompt_set(system_prompt, user_prompt)
    validation = validate_dataset(items, train, val, prompt_set, documents, chunks, banned)
    mismatched: list[str] = []
    for item in items:
        for unit in item.supporting:
            fresh = F2.verify(unit.fact, chunks.get(unit.doc_id, []))
            if fresh is None:
                mismatched.append(f"{item.item_id}:{unit.entity}:{unit.kind}")
    artifact_errors: list[str] = []
    examples_by_id = {example.example_id: example for example in train + val}
    for split, rows in (("train", read_jsonl(out / "train.jsonl")), ("val", read_jsonl(out / "val.jsonl"))):
        seen: set[str] = set()
        for row in rows:
            example_id = row.get("example_id")
            if example_id in seen:
                artifact_errors.append(f"{split}: duplicate example {example_id}")
            seen.add(example_id)
            example = examples_by_id.get(example_id)
            if example is None:
                artifact_errors.append(f"{split}: foreign example {example_id}")
                continue
            if example.split != split:
                artifact_errors.append(f"{split}: split mismatch {example_id}")
            if row.get("messages") != example.messages(prompt_set):
                artifact_errors.append(f"{split}: messages mismatch {example_id}")
        expected = {example.example_id for example in (train if split == "train" else val)}
        if seen != expected:
            artifact_errors.append(f"{split}: example set mismatch")
    validation["artifact_errors"] = artifact_errors
    validation["mismatched_facts"] = mismatched
    validation["ok"] = validation["ok"] and not mismatched and not artifact_errors
    return validation


def task_sha_fnv(value: object) -> str:
    """Match the annotator's FNV-1a task hash (8 hex chars)."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = 2166136261
    for char in text:
        digest ^= ord(char)
        digest = (digest * 16777619) & 0xFFFFFFFF
    return f"{digest:08x}"


def apply_review(
    dataset_out: Path, reviewer_path: Path, export_path: Path, output: Path,
    corpus: Path, queries: Path, dev: Path, complex_manifest: Path,
    system_prompt: Path, user_prompt: Path,
) -> dict:
    from dataclasses import replace

    reviewer = json.loads(reviewer_path.read_text(encoding="utf-8"))
    expected = task_sha_fnv(reviewer)
    dataset_manifest = json.loads((dataset_out / "manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("reviewer_task_sha") != expected:
        raise SystemExit("reviewer payload bukan dari dataset kanonis")
    if dataset_manifest.get("reviewer_payload_sha256") != sha256_json(reviewer):
        raise SystemExit("reviewer payload hash tidak cocok dengan manifest")
    rows = [json.loads(line) for line in export_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("review export kosong")
    if len({row.get("annotator") for row in rows}) != 1:
        raise SystemExit("review export harus dari satu reviewer")
    by_task = {task["task_id"]: task for task in reviewer["tasks"]}
    updates: dict[str, dict] = {}
    seen: set[str] = set()
    for row in rows:
        task_id = row.get("task_id")
        if task_id in seen:
            raise SystemExit(f"{task_id}: task duplikat")
        seen.add(task_id)
        if row.get("task_sha256") != expected:
            raise SystemExit(f"{task_id}: task hash tidak cocok")
        if task_id not in by_task:
            raise SystemExit(f"{task_id}: task asing")
        if row.get("status") not in ("accept", "edit"):
            raise SystemExit(f"{task_id}: status {row.get('status')}")
        text = row.get("target_final") or row.get("target_original") or ""
        try:
            target = json.loads(text)
        except json.JSONDecodeError as error:
            raise SystemExit(f"{task_id}: target bukan JSON: {error}") from error
        if set(target) != {"answer", "citations", "abstain"}:
            raise SystemExit(f"{task_id}: schema target")
        updates[task_id] = target
    missing = sorted(set(by_task) - seen)

    items, train, val = load_dataset(dataset_out)
    all_examples = train + val
    reviewed = [replace(example, target=updates.get(example.example_id, example.target)) for example in all_examples]
    documents, chunks = _load_corpus(corpus)
    names = [F.entity_from_title(doc["title"]) for doc in documents]
    banned, _ = _benchmark_entities(queries, complex_manifest, dev, names)
    prompt_set = load_prompt_set(system_prompt, user_prompt)
    validation = validate_dataset(items, [e for e in reviewed if e.split == "train"],
                                  [e for e in reviewed if e.split == "val"], prompt_set,
                                  documents, chunks, banned)
    if not validation["ok"]:
        raise SystemExit(f"reviewed dataset gagal gates: {validation['errors'][:5]}")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "items.jsonl", [item.as_dict() for item in items])
    write_jsonl(output / "examples.jsonl", [example.as_dict() for example in reviewed])
    write_jsonl(output / "train.jsonl", [{"item_id": e.item_id, "example_id": e.example_id,
                                          "variant": e.variant, "messages": e.messages(prompt_set)}
                                         for e in reviewed if e.split == "train"])
    write_jsonl(output / "val.jsonl", [{"item_id": e.item_id, "example_id": e.example_id,
                                        "variant": e.variant, "messages": e.messages(prompt_set)}
                                       for e in reviewed if e.split == "val"])
    manifest = dataset_manifest
    manifest["human_review_status"] = "completed" if not missing else "partial"
    manifest["review_export_sha256"] = sha256_file(export_path)
    manifest["reviewer_payload_sha256"] = sha256_json(reviewer)
    manifest["reviewer_task_sha"] = expected
    manifest["review_rows"] = len(rows)
    manifest["review_missing_count"] = len(missing)
    manifest["review_missing_tasks"] = missing[:20]
    manifest["validation"] = {"ok": validation["ok"], "n_errors": validation["n_errors"],
                              "copied_examples": len(validation["copied_examples"]),
                              "truncated_examples": len(validation["truncated_examples"])}
    manifest["items_sha256"] = sha256_file(output / "items.jsonl")
    manifest["examples_sha256"] = sha256_file(output / "examples.jsonl")
    manifest["train_sha256"] = sha256_file(output / "train.jsonl")
    manifest["val_sha256"] = sha256_file(output / "val.jsonl")
    (output / "review_export.jsonl").write_text(export_path.read_text(encoding="utf-8"), encoding="utf-8")
    write_json(output / "reviewer.json", reviewer)
    write_json(output / "manifest.json", manifest)
    write_json(output / "validation.json", validation)
    return manifest
