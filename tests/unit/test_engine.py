"""Variant switching in the API engine, including the B4 repair path."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from pokerag.api.engine import VariantEngine
from pokerag.llm.execution import PromptGenerator
from pokerag.llm.base import Completion
from pokerag.llm.config import load_ladder
from pokerag.llm.prompts import load_prompt_set
from pokerag.retrieval.config import load_retrieval_config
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
        retrieval=load_retrieval_config(ROOT / "configs/retrieval.serve.yaml"),
    )
    engine.set_snapshot(ROOT / "artifacts/corpus/pokerag-corpus-v2")

    answer, hits = engine.answer("B4", "What type is Cloyster?")

    assert hits
    assert answer.abstained is True
    assert "strict claim verifier" in base.prompts[1]
    assert len(base.prompts) == 4  # answer, verdict, repair, verdict


class CountingRetriever:
    index_version = "idx"
    strategy = "heading"

    def __init__(self) -> None:
        self.calls: list[int] = []

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5, filters=None):
        self.calls.append(top_k)
        return [
            replace(hit(), chunk_id=f"c{index}", rank=index + 1)
            for index in range(12)
        ]

    def close(self) -> None:
        return None


class SeqReranker:
    name = "seq"

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls = 0

    def rerank(self, query, hits, top_k):
        score = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1
        return [
            replace(item, score=score, rank=index + 1)
            for index, item in enumerate(list(hits)[:top_k])
        ]


def build_engine(retriever, reranker):
    ladder = load_ladder(LADDER)
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        base=RepairBase(),  # type: ignore[arg-type]
        retriever_for=lambda strategy: retriever,
        reranker=reranker,
        retrieval=load_retrieval_config(ROOT / "configs/retrieval.serve.yaml"),
    )
    engine.set_snapshot(ROOT / "artifacts/corpus/pokerag-corpus-v2")
    return engine


def test_engine_retries_once_and_keeps_final_top_k():
    retriever = CountingRetriever()
    reranker = SeqReranker([0.2, 0.9])
    engine = build_engine(retriever, reranker)

    hits = engine.retrieve("B4", "What type is Cloyster?")

    assert retriever.calls == [20, 40]
    assert len(hits) <= 5


def test_engine_uses_canonical_sufficiency(monkeypatch):
    from pokerag.llm import execution as execution_module

    seen: list[str] = []
    real = execution_module.evidence_sufficiency

    def spy(hits, matcher, *, question):
        seen.append(question)
        return real(hits, matcher, question=question)

    monkeypatch.setattr(execution_module, "evidence_sufficiency", spy)
    engine = build_engine(CountingRetriever(), SeqReranker([0.9]))

    engine.retrieve("B4", "What type is Cloyster?")

    assert seen == ["What type is Cloyster?"]


class AgentFakeBase:
    system_text = "system"

    def messages(self, question, evidence):
        return [{"role": "user", "content": question}]

    def complete(self, messages, max_new_tokens=None, use_adapter=True):
        system = messages[0]["content"]
        if "strict claim verifier" in system:
            return Completion(text='{"supported": true, "reason": "ok"}', prompt_tokens=1, completion_tokens=1)
        return Completion(
            text='{"answer": "ok", "citations": [], "abstain": false}',
            prompt_tokens=1,
            completion_tokens=1,
        )


class FakeRegistry:
    names = ("document_version", "generation_check")

    def execute(self, name, arguments):
        raise AssertionError("tool tidak boleh dipanggil pada smoke ini")

    def schema_sha256(self):
        return "schema"


def test_engine_switches_b4_b6_b4_without_tools() -> None:
    ladder = load_ladder(LADDER)
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(ROOT / "configs/retrieval.serve.yaml"),
        base=AgentFakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: Retriever(),
        reranker=Reranker(),
        tool_registry=FakeRegistry(),
    )
    engine.set_snapshot(ROOT / "artifacts/corpus/pokerag-corpus-v2")

    b4 = engine.execute("B4", "What type is Cloyster?")
    b6 = engine.execute("B6", "What type is Cloyster?")
    b4_again = engine.execute("B4", "What type is Cloyster?")

    assert b4.answer.tool_trace == ()
    assert b6.answer.tool_trace == ()
    assert b6.answer.verified is True
    assert b4_again.answer.tool_trace == ()
    assert "B6" in engine.variant_names()
