"""Variant switching in the API engine, including the B4 repair path."""

from __future__ import annotations

import json
from pathlib import Path

from pokerag.api.engine import PromptGenerator, VariantEngine
from pokerag.llm.base import Completion
from pokerag.llm.config import load_ladder
from pokerag.llm.prompts import load_prompt_set
from pokerag.retrieval.types import Hit

ROOT = Path(__file__).resolve().parents[2]
LADDER = ROOT / "configs" / "ladder.yaml"


def hit() -> Hit:
    return Hit(
        chunk_id="c1",
        score=0.9,
        rank=1,
        source="rerank",
        doc_id="bulba:0000091",
        text="Cloyster is a Water / Ice Pokemon.",
        heading_path=[],
        char_start=0,
        char_end=40,
        url="",
    )


def supported() -> str:
    return json.dumps({"supported": False, "reason": "Steel belongs to another Pokemon"})


class RepairBase:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, messages, max_new_tokens=None, use_adapter=True):
        system = messages[0]["content"]
        self.prompts.append(system)
        if "strict claim verifier" in system:
            return Completion(text=supported(), prompt_tokens=10, completion_tokens=5)
        return Completion(
            text='{"answer": "Steel", "citations": [1], "abstain": false}',
            prompt_tokens=20,
            completion_tokens=8,
        )


class Retriever:
    def search(self, query: str, mode: str = "hybrid", top_k: int = 5):
        return [hit()]

    def close(self):
        return None


class Reranker:
    def rerank(self, query, hits, top_k):
        return list(hits)[:top_k]


def test_prompt_generator_delegates_complete():
    base = RepairBase()
    prompts = load_prompt_set(
        ROOT / "configs/prompts/grounded_system.txt",
        ROOT / "configs/prompts/grounded_user.txt",
    )
    generator = PromptGenerator("B4", base, prompts, True)
    completion = generator.complete([{"role": "system", "content": "x"}])
    assert completion.text


def test_b4_repair_path_does_not_raise_attribute_error():
    ladder = load_ladder(LADDER)
    base = RepairBase()
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        base=base,  # type: ignore[arg-type]
        retriever_for=lambda strategy: Retriever(),
        reranker=Reranker(),
    )
    engine.set_snapshot(ROOT / "artifacts/corpus/pokerag-corpus-v2")

    answer, hits = engine.answer("B4", "What type is Cloyster?")

    assert hits
    assert answer.abstained is True
    assert "strict claim verifier" in base.prompts[1]
    assert len(base.prompts) == 4  # answer, verdict, repair, verdict
