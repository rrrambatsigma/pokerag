"""Deterministic parity between the API, pinned API and the offline runner."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from pokerag.api.app import create_app
from pokerag.api.engine import VariantEngine
from pokerag.llm.base import Answer, Completion
from pokerag.llm.config import load_ladder
from pokerag.llm.execution import CitationBuilder, build_effective_config
from pokerag.llm.prompts import load_prompt_set
from pokerag.llm.runner import run_variant
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.types import Hit

ROOT = Path(__file__).resolve().parents[2]
LADDER = ROOT / "configs/ladder.yaml"
SERVE = ROOT / "configs/retrieval.serve.yaml"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"


def hit(chunk_id: str, score: float, rank: int = 1) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        score=score,
        rank=rank,
        source="rerank",
        doc_id="bulba:0000091",
        text="Cloyster is a Water / Ice Pokemon.",
        heading_path=[],
        char_start=0,
        char_end=20,
        url="",
    )


class SeqRetriever:
    index_version = "idx123"
    strategy = "heading"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5, filters=None):
        self.calls.append((query, mode, top_k))
        if top_k <= 20:
            return [hit("c1", 0.9)]
        return [hit("c1", 0.9), hit("c2", 0.8, 2), hit("c3", 0.7, 3)]

    def close(self) -> None:
        return None


class SeqReranker:
    name = "seq"

    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query, hits, top_k):
        score = 0.2 if self.calls == 0 else 0.9
        self.calls += 1
        return [
            replace(item, score=score, rank=index + 1)
            for index, item in enumerate(list(hits)[:top_k])
        ]


class RecorderGenerator:
    name = "recorder"

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def generate(self, question: str, evidence):
        self.calls.append((question, tuple(item.chunk_id for item in evidence)))
        cited = (evidence[0].chunk_id,) if evidence else ()
        return Answer(text="Cloyster is Water / Ice.", cited_chunk_ids=cited)


class FakeBase:
    """Stand-in for QwenGenerator used by VariantEngine."""

    system_text = "system"

    def __init__(self) -> None:
        self.generation_calls = 0
        self.verifier_calls = 0

    def complete(self, messages, max_new_tokens=None, use_adapter=True):
        system = messages[0]["content"]
        if "strict claim verifier" in system:
            self.verifier_calls += 1
            return Completion(
                text=json.dumps({"supported": True, "reason": "ok"}),
                prompt_tokens=5,
                completion_tokens=2,
            )
        self.generation_calls += 1
        return Completion(
            text=json.dumps(
                {"answer": "Cloyster is Water / Ice.", "citations": [1], "abstain": False}
            ),
            prompt_tokens=20,
            completion_tokens=8,
        )


def query_file(tmp_path: Path) -> Path:
    path = tmp_path / "queries.csv"
    path.write_text(
        "query_id,text,slice\nq1,What type is Cloyster?,single_hop\n",
        encoding="utf-8",
    )
    return path


def runner_trace(tmp_path: Path) -> tuple[dict, list[tuple[str, tuple[str, ...]]]]:
    generator = RecorderGenerator()
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        retrieval_config=SERVE,
        generator=generator,
        retriever=SeqRetriever(),
        reranker=SeqReranker(),
    )
    prediction = json.loads(
        (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    return prediction, generator.calls


def engine_trace() -> tuple[dict, FakeBase]:
    ladder = load_ladder(LADDER)
    base = FakeBase()
    retrieval = SeqRetriever()
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=base,  # type: ignore[arg-type]
        retriever_for=lambda _strategy: retrieval,
        reranker=SeqReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    result = engine.execute("B4", "What type is Cloyster?")
    return result.trace.model_dump(mode="json"), base


def pinned_trace() -> tuple[dict, RecorderGenerator]:
    generator = RecorderGenerator()
    app = create_app(
        config_path=SERVE,
        retrievers={"heading": SeqRetriever()},
        generator=generator,
        reranker=SeqReranker(),
        variant_name="B4",
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "What type is Cloyster?",
                "settings": {
                    "dense": True,
                    "bm25": False,
                    "strategy": "fixed",
                    "topK": 3,
                },
            },
        )
    return response.json()["message"], generator


def retrieval_summary(trace: dict) -> dict:
    retrieval = trace["retrieval"]
    return {
        "mode": retrieval["mode"],
        "strategy": retrieval["strategy"],
        "subqueries": retrieval["subqueries"],
        "candidates": [item["chunk_id"] for item in retrieval["candidates"]],
        "final": [item["chunk_id"] for item in retrieval["final_evidence"]],
        "scores": [item["score"] for item in retrieval["final_evidence"]],
        "sufficiency": retrieval["sufficiency"],
        "attempts": retrieval["attempts"],
        "retried": retrieval["retried"],
    }


def test_runner_engine_and_pinned_api_share_retrieval(tmp_path: Path) -> None:
    prediction, runner_calls = runner_trace(tmp_path)
    engine_dump, base = engine_trace()
    pinned_message, pinned_generator = pinned_trace()

    runner = retrieval_summary(prediction["trace"])
    engine = retrieval_summary(engine_dump)
    pinned = pinned_message["retrieval"]

    assert runner == engine
    assert pinned["retry_triggered"] is True
    assert pinned["sufficiency"][-1]["score"] == runner["sufficiency"]
    assert len(pinned["sufficiency"]) == len(runner["attempts"])
    assert runner["subqueries"] == ["What type is Cloyster?"]
    assert runner["candidates"] == ["c1"]
    assert runner["final"] == ["c1", "c2", "c3"]
    assert runner["retried"] is True
    assert runner["sufficiency"] == 0.9
    assert len(runner["attempts"]) == 2

    assert runner_calls == [("What type is Cloyster?", ("c1", "c2", "c3"))]
    assert base.generation_calls == 1
    assert pinned_generator.calls == [("What type is Cloyster?", ("c1", "c2", "c3"))]


def test_pinned_api_ignores_ui_mode_strategy_and_topk() -> None:
    retriever = SeqRetriever()
    app = create_app(
        config_path=SERVE,
        retrievers={"heading": retriever},
        generator=RecorderGenerator(),
        reranker=SeqReranker(),
        variant_name="B4",
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "What type is Cloyster?",
                "settings": {
                    "dense": True,
                    "bm25": False,
                    "strategy": "fixed",
                    "topK": 3,
                },
            },
        )

    assert response.status_code == 200
    assert retriever.calls == [
        ("What type is Cloyster?", "hybrid", 20),
        ("What type is Cloyster?", "hybrid", 40),
    ]


def test_effective_config_marks_overrides_and_keeps_ladder_threshold() -> None:
    ladder = load_ladder(LADDER)
    retrieval = load_retrieval_config(SERVE)
    prompts = load_prompt_set(
        ROOT / ladder.configs["B4"].system_prompt,
        ROOT / ladder.configs["B4"].user_prompt,
    )
    canonical = build_effective_config(
        ladder=ladder,
        variant_name="B4",
        retrieval=retrieval,
        root=ROOT,
        prompts=prompts,
        seed=ladder.sampling.seeds[0],
        device=None,
        load_in_4bit=False,
    )
    assert canonical.canonical is True
    assert canonical.sufficiency["threshold"] == ladder.sufficiency.threshold
    assert canonical.retrieval["filter_allowed"] is True

    customized = build_effective_config(
        ladder=ladder,
        variant_name="B4",
        retrieval=retrieval,
        root=ROOT,
        prompts=prompts,
        seed=ladder.sampling.seeds[0],
        device=None,
        load_in_4bit=False,
        overrides={"mode": "bm25"},
    )
    assert customized.canonical is False
    assert customized.overrides == {"mode": "bm25"}
    assert customized.retrieval["mode"] == "bm25"
    assert customized.sufficiency["threshold"] == ladder.sufficiency.threshold


def test_b0_b2_filter_is_disabled() -> None:
    ladder = load_ladder(LADDER)
    retrieval = load_retrieval_config(SERVE)
    for variant in ("B0", "B1", "B2"):
        prompts = load_prompt_set(
            ROOT / ladder.configs[variant].system_prompt,
            ROOT / ladder.configs[variant].user_prompt,
        )
        config = build_effective_config(
            ladder=ladder,
            variant_name=variant,
            retrieval=retrieval,
            root=ROOT,
            prompts=prompts,
            seed=ladder.sampling.seeds[0],
            device=None,
            load_in_4bit=False,
        )
        assert config.retrieval["filter_allowed"] is False


def test_trace_marks_skipped_and_unobserved_stages() -> None:
    ladder = load_ladder(LADDER)
    retrieval = load_retrieval_config(SERVE)
    retriever = SeqRetriever()
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=retrieval,
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: retriever,
        reranker=None,
    )
    result = engine.execute("B1", "What is the catch rate of Cloyster?")
    trace = result.trace

    assert trace.retrieval is not None
    assert trace.retrieval.subqueries is None
    assert trace.retrieval.candidates is None
    assert trace.retrieval.final_evidence == []
    assert trace.stage("retrieval").status == "skipped"
    assert trace.stage("sufficiency").status == "skipped"
    assert trace.stage("tools").status == "skipped"
    assert trace.stage("verification").status == "skipped"


def test_trace_citations_exclude_ui_fallback() -> None:
    evidence = [hit("c1", 0.9)]
    answer = Answer(text="plain", cited_chunk_ids=())
    assert CitationBuilder.model_citations(answer, evidence) == ()
    assert len(CitationBuilder.display_fallback(answer, evidence, enabled=True)) == 1
    assert CitationBuilder.manifest_projection(answer, evidence) == []


class FixedReranker(SeqReranker):
    def __init__(self, score: float) -> None:
        super().__init__()
        self._score = score

    def rerank(self, query, hits, top_k):
        self.calls += 1
        return [
            replace(item, score=self._score, rank=index + 1)
            for index, item in enumerate(list(hits)[:top_k])
        ]


def engine_with(retriever, reranker) -> tuple[VariantEngine, FakeBase]:
    ladder = load_ladder(LADDER)
    base = FakeBase()
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=base,  # type: ignore[arg-type]
        retriever_for=lambda _strategy: retriever,
        reranker=reranker,
    )
    engine.set_snapshot(SNAPSHOT)
    return engine, base


class SameHitRetriever(SeqRetriever):
    def search(self, query: str, mode: str = "hybrid", top_k: int = 5, filters=None):
        self.calls.append((query, mode, top_k))
        return [hit("c1", 0.9)]


class EmptyRetriever(SeqRetriever):
    def search(self, query: str, mode: str = "hybrid", top_k: int = 5, filters=None):
        self.calls.append((query, mode, top_k))
        return []


def test_retry_without_new_candidates_keeps_evidence() -> None:
    engine, base = engine_with(SameHitRetriever(), FixedReranker(0.2))
    result = engine.execute("B4", "What type is Cloyster?")

    assert result.retrieval.retried is True
    assert len(result.retrieval.attempts) == 1
    assert [item.chunk_id for item in result.retrieval.hits] == ["c1"]
    assert base.generation_calls == 1
    assert result.answer.abstained is False


def test_low_sufficiency_still_reaches_generator() -> None:
    engine, base = engine_with(SeqRetriever(), FixedReranker(0.1))
    result = engine.execute("B4", "What type is Cloyster?")

    assert result.retrieval.sufficiency == 0.1
    assert result.answer.abstained is False
    assert base.generation_calls == 1
    assert result.trace.stage("generation").status == "completed"


def test_empty_retrieval_is_recorded_as_empty_not_missing() -> None:
    engine, base = engine_with(EmptyRetriever(), FixedReranker(0.1))
    result = engine.execute("B4", "What type is Cloyster?")

    assert result.trace.retrieval is not None
    assert result.trace.retrieval.candidates == []
    assert result.trace.retrieval.final_evidence == []
    assert result.trace.retrieval.subqueries == ["What type is Cloyster?"]
    assert base.generation_calls == 1


def test_trace_is_json_serializable() -> None:
    engine, _ = engine_with(SeqRetriever(), SeqReranker())
    result = engine.execute("B4", "What type is Cloyster?")
    payload = json.loads(result.trace.model_dump_json())
    assert payload["trace_version"] == "v1"
    assert payload["variant"] == "B4"
    assert payload["retrieval"]["final_evidence"][0]["chunk_id"] == "c1"
