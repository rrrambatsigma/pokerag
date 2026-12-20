"""Stage-level trace instrumentation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from qdrant_client.http.models import ScoredPoint  # noqa: F401

from pokerag.api.app import create_app
from pokerag.api.engine import VariantEngine
from pokerag.llm.base import Answer, Completion
from pokerag.llm.config import load_ladder
from pokerag.llm.execution import build_effective_config
from pokerag.llm.prompts import load_prompt_set
from pokerag.llm.runner import run_variant
from pokerag.llm.trace_recorder import TraceRecorder, current_recorder, trace_scope
from pokerag.retrieval.config import load_retrieval_config
from pokerag.retrieval.types import Fused, Hit, RawHit

ROOT = Path(__file__).resolve().parents[2]
LADDER = ROOT / "configs/ladder.yaml"
SERVE = ROOT / "configs/retrieval.serve.yaml"
SNAPSHOT = ROOT / "artifacts/corpus/pokerag-corpus-v2"


def hit(chunk_id: str, score: float, rank: int = 1) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        score=score,
        rank=rank,
        source="hybrid",
        doc_id="bulba:0000091",
        text="Cloyster is a Water / Ice Pokemon.",
        heading_path=[],
        char_start=0,
        char_end=20,
        url="",
    )


class TracingRetriever:
    index_version = "idx123"
    strategy = "heading"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query, mode="hybrid", top_k=5, filters=None, observer=None):
        self.calls.append((mode, top_k))
        dense = [RawHit("c1", 0.9, {}), RawHit("c2", 0.8, {})]
        bm25 = [RawHit("c2", 12.0, {}), RawHit("c3", 9.0, {})]
        if observer is not None:
            observer.dense(top_k, dense)
            observer.bm25(top_k, bm25)
            observer.filtered("dense", dense, dense, [item.chunk_id for item in dense])
            observer.filtered("bm25", bm25, bm25, [item.chunk_id for item in bm25])
            fused = [
                Fused("c1", 0.2, {"dense": 1}),
                Fused("c2", 0.18, {"dense": 2, "bm25": 1}),
                Fused("c3", 0.09, {"bm25": 2}),
            ]
            observer.fused(fused, fused[:top_k])
            observer.selected([item.chunk_id for item in fused[:top_k]])
        result = [hit("c1", 0.9, 1), hit("c2", 0.8, 2)]
        if top_k > 20:
            result.append(hit("c4", 0.7, 3))
        return result[:top_k]

    def close(self) -> None:
        return None


class TracingReranker:
    name = "tracing"

    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query, hits, top_k, *, observer=None):
        score = 0.2 if self.calls == 0 else 0.9
        self.calls += 1
        pairs = [(item, score - index * 0.01) for index, item in enumerate(hits)]
        sorted_full = sorted(pairs, key=lambda pair: pair[1], reverse=True)
        selected = sorted_full[:top_k]
        if observer is not None:
            observer(
                device="cpu",
                dtype="float32",
                input_hits=list(hits),
                scores=pairs,
                sorted_full=sorted_full,
                selected=selected,
            )
        return [
            replace(item, score=value, rank=rank)
            for rank, (item, value) in enumerate(selected, start=1)
        ]


class FakeBase:
    system_text = "system"

    def complete(self, messages, max_new_tokens=None, use_adapter=True):
        return Completion(text="unused", prompt_tokens=1, completion_tokens=1)


def config_for(variant: str, **overrides):
    ladder = load_ladder(LADDER)
    prompts = load_prompt_set(
        ROOT / ladder.configs[variant].system_prompt,
        ROOT / ladder.configs[variant].user_prompt,
    )
    config = build_effective_config(
        ladder=ladder,
        variant_name=variant,
        retrieval=load_retrieval_config(SERVE),
        root=ROOT,
        prompts=prompts,
        seed=ladder.sampling.seeds[0],
        device=None,
        load_in_4bit=False,
        overrides=overrides or None,
    )
    return ladder, prompts, config


def test_retrieval_attempts_and_rerank_details() -> None:
    ladder, prompts, config = config_for("B4")
    retriever = TracingRetriever()
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: retriever,
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4", query_id="q1")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)
    trace = recorder.trace

    assert [attempt.attempt for attempt in trace.attempts] == [1, 2]
    first, second = trace.attempts
    assert first.reason == "initial"
    assert first.requested_candidates == 20
    subquery = first.subqueries[0]
    assert [item.chunk_id for item in subquery.dense.hits] == ["c1", "c2"]
    assert [item.chunk_id for item in subquery.bm25.hits] == ["c2", "c3"]
    assert subquery.fused_full[0].contributions["dense"] == 2.0 / (10 + 1)
    assert [item.chunk_id for item in subquery.fused_selected] == ["c1", "c2", "c3"]
    assert first.rerank is not None
    assert first.rerank.device == "cpu"
    assert first.rerank.dtype == "float32"
    assert len(first.rerank.scores) == 2
    assert [item.chunk_id for item in first.rerank.sorted_full] == ["c1", "c2"]
    assert first.retry_triggered is True
    assert second.reason == "retry"
    assert second.requested_candidates == 40
    assert second.retry_new_candidates == ["c4"]
    assert second.rerank is not None
    assert [item.chunk_id for item in second.rerank.input] == ["c1", "c2", "c4"]
    assert [item.chunk_id for item in second.final_evidence] == ["c1", "c2", "c4"]
    names = [event.name for event in trace.events]
    assert names.index("retrieval") < names.index("generation")


def test_trace_off_and_on_have_same_components(tmp_path: Path) -> None:
    class Generator:
        name = "fake"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, question, evidence):
            self.calls += 1
            return Answer(text="ok", cited_chunk_ids=(evidence[0].chunk_id,) if evidence else ())

    queries = tmp_path / "q.csv"
    queries.write_text("query_id,text,slice\nq1,What type is Cloyster?,single_hop\n")
    off_gen = Generator()
    off_retriever = TracingRetriever()
    off_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=queries,
        limit=1,
        out_root=tmp_path / "off",
        retrieval_config=SERVE,
        generator=off_gen,
        retriever=off_retriever,
        reranker=TracingReranker(),
    )
    on_gen = Generator()
    on_retriever = TracingRetriever()
    on_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=queries,
        limit=1,
        out_root=tmp_path / "on",
        retrieval_config=SERVE,
        generator=on_gen,
        retriever=on_retriever,
        reranker=TracingReranker(),
        trace_enabled=True,
    )

    assert off_gen.calls == on_gen.calls == 1
    assert off_retriever.calls == on_retriever.calls
    off_pred = json.loads((off_dir / "predictions.jsonl").read_text().splitlines()[0])
    on_pred = json.loads((on_dir / "predictions.jsonl").read_text().splitlines()[0])
    assert off_pred["text"] == on_pred["text"]
    assert off_pred["citations"] == on_pred["citations"]
    assert (off_dir / "traces.jsonl").exists() is False
    assert (on_dir / "traces.jsonl").exists() is True
    manifest = json.loads((on_dir / "manifest.json").read_text())
    assert manifest["extra"]["trace"]["schema"] == "v2"
    assert manifest["extra"]["trace"]["count"] == 1
    assert manifest["extra"]["trace"]["bytes"] > 0


def test_api_trace_is_optional() -> None:
    class Generator:
        name = "fake"

        def generate(self, question, evidence):
            return Answer(text="ok", cited_chunk_ids=(evidence[0].chunk_id,) if evidence else ())

    app = create_app(
        config_path=SERVE,
        retrievers={"heading": TracingRetriever()},
        generator=Generator(),
        reranker=TracingReranker(),
        variant_name="B4",
    )
    from fastapi.testclient import TestClient

    with TestClient(app) as http:
        plain = http.post("/api/chat", json={"message": "What type is Cloyster?"})
        traced = http.post(
            "/api/chat",
            json={"message": "What type is Cloyster?", "include_trace": True},
        )

    assert plain.json()["trace"] is None
    assert traced.json()["trace"]["trace_version"] == "v2"
    assert traced.json()["trace"]["attempts"][0]["subqueries"][0]["dense"]["hits"]


def test_model_call_truncation_and_adapter_flags(monkeypatch) -> None:
    from pokerag.llm import trace_recorder as recorder_module

    monkeypatch.setattr(recorder_module, "MAX_RAW_CHARS", 5)
    recorder = TraceRecorder(
        variant="B4", canonical=True, effective_config={}, run_id="r", query_id="q"
    )
    call_id = recorder.model_call(
        kind="initial_generation",
        messages=[{"role": "user", "content": "x"}],
        raw_output="0123456789",
        model_id="m",
        revision="rev",
        tokenizer="tok",
        sampling={"temperature": 0.2},
        max_new_tokens=512,
        adapter_available=False,
        adapter_requested=True,
        prompt_tokens=3,
        completion_tokens=2,
        duration_ms=1.0,
    )
    call = recorder.trace.generation_calls[0]
    assert call.truncated is True
    assert call.original_chars == 10
    assert call.stored_chars == 5
    assert call.adapter_active is False

    recorder.model_call(
        kind="repair",
        messages=[],
        raw_output="ok",
        model_id="m",
        revision="rev",
        tokenizer="tok",
        sampling=None,
        max_new_tokens=256,
        adapter_available=True,
        adapter_requested=True,
        prompt_tokens=1,
        completion_tokens=1,
        duration_ms=1.0,
    )
    assert recorder.trace.generation_calls[1].adapter_active is True
    recorder.parse(call_id, "json", {"answer": "a"})
    assert recorder.trace.generation_calls[0].parse_mode == "json"


def test_context_isolation_across_threads() -> None:
    import threading

    seen: dict[str, str] = {}

    def worker(name: str) -> None:
        recorder = TraceRecorder(
            variant="B4", canonical=True, effective_config={}, query_id=name
        )
        with trace_scope(recorder):
            seen[name] = current_recorder().trace.query_id

    threads = [threading.Thread(target=worker, args=(f"q{index}",)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == {"q0": "q0", "q1": "q1", "q2": "q2", "q3": "q3"}


def test_error_trace_propagates() -> None:
    ladder, prompts, config = config_for("B4")

    class Broken:
        name = "broken"

        def generate(self, question, evidence):
            raise RuntimeError("boom")

    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: TracingRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    engine._generator = lambda _name: Broken()  # type: ignore[assignment]
    recorder = engine.start_trace("B4")
    try:
        engine.execute("B4", "What type is Cloyster?", recorder=recorder)
    except RuntimeError as error:
        assert str(error) == "boom"
    else:
        raise AssertionError("exception harus naik")
    assert recorder.trace.status == "error"
    assert recorder.trace.error == "boom"


def test_verifier_uses_its_own_token_budget() -> None:
    from pokerag.llm.verify import QwenVerifier

    class Model:
        system_text = "system"

        def __init__(self) -> None:
            self.max_new_tokens = None
            self.use_adapter = None

        def complete(self, messages, *, max_new_tokens=None, use_adapter=True):
            self.max_new_tokens = max_new_tokens
            self.use_adapter = use_adapter
            return Completion(
                text=json.dumps({"supported": True, "reason": "ok"}),
                prompt_tokens=1,
                completion_tokens=1,
            )

    model = Model()
    verifier = QwenVerifier(model, "system", "{evidence}{question}{answer}")
    verifier.verify("q", Answer(text="a"), [])
    assert model.max_new_tokens == 256
    assert model.use_adapter is False


def test_tool_events_record_authorization_and_data() -> None:
    from pokerag.llm.execution import (
        CitationBuilder,
        ExecutionPipeline,
        GeneratorFactory,
        RetrievalPipeline,
        RetrievalResult,
    )
    from pokerag.llm.trace import RetrievalTrace

    ladder, prompts, config = config_for("B6")
    recorder = TraceRecorder(
        variant="B6", canonical=True, effective_config=config.model_dump(), query_id="q1"
    )

    class TooledGenerator:
        name = "tooled"

        def generate(self, question, evidence):
            return Answer(
                text="revision 1",
                cited_chunk_ids=(),
                tool_trace=(
                    {
                        "tool": "document_version",
                        "arguments": {"doc_id": "d1"},
                        "trigger": "temporal_repair",
                        "authorized": False,
                        "ok": False,
                        "error": "not_allowed",
                        "data": None,
                    },
                ),
                authorization_summary={"calls": 1, "allowed": 0, "denied": 1},
            )

    pipeline = ExecutionPipeline(
        RetrievalPipeline(lambda _strategy: TracingRetriever(), None, None),
        GeneratorFactory(ladder, ROOT),
    )
    result = RetrievalResult(
        subqueries=("q",),
        candidates=tuple(),
        hits=(hit("c1", 0.9),),
        sufficiency=None,
        titles=tuple(),
        attempts=tuple(),
        retried=False,
        filters=None,
        trace=RetrievalTrace(mode="off"),
    )
    pipeline.generate_stage(
        "q",
        result,
        TooledGenerator(),
        config,
        recorder=recorder,
    )
    tool = recorder.trace.tool_calls[0]
    assert tool.tool == "document_version"
    assert tool.trigger == "temporal_repair"
    assert tool.authorized is False
    assert tool.error == "not_allowed"
    assert recorder.trace.status == "ok"


def test_multiple_subqueries_in_both_attempts(monkeypatch) -> None:
    import pokerag.llm.execution as execution_module

    monkeypatch.setattr(execution_module, "plan_subqueries", lambda _q: ["a", "b"])
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: TracingRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    assert [len(attempt.subqueries) for attempt in recorder.trace.attempts] == [2, 2]
    assert [item.text for item in recorder.trace.attempts[0].subqueries] == ["a", "b"]


class SameRetriever(TracingRetriever):
    def search(self, query, mode="hybrid", top_k=5, filters=None, observer=None):
        self.calls.append((mode, top_k))
        hits = [hit("c1", 0.9, 1)]
        if observer is not None:
            observer.dense(top_k, [RawHit("c1", 0.9, {})])
            observer.bm25(top_k, [])
            observer.selected(["c1"])
        return hits


def test_retry_without_new_candidates_is_explicit() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: SameRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    first, second = recorder.trace.attempts
    assert first.retry_triggered is True
    assert second.retry_new_candidates == []
    assert second.rerank is None
    assert [item.chunk_id for item in second.final_evidence] == ["c1"]


class WideRetriever(TracingRetriever):
    def search(self, query, mode="hybrid", top_k=5, filters=None, observer=None):
        self.calls.append((mode, top_k))
        hits = [hit(f"w{index}", 0.9 - index * 0.01, index + 1) for index in range(8)]
        if observer is not None:
            observer.dense(top_k, [RawHit(item.chunk_id, item.score, {}) for item in hits])
            observer.selected([item.chunk_id for item in hits])
        return hits


def test_reranker_scores_cover_all_candidates_before_topk() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: WideRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    rerank = recorder.trace.attempts[0].rerank
    assert len(rerank.input) == 8
    assert len(rerank.scores) == 8
    assert len(rerank.sorted_full) == 8
    assert len(rerank.selected) == 5
    assert recorder.trace.run_timing["active_ms"] > 0


class TraceBase(FakeBase):
    def complete(self, messages, max_new_tokens=None, use_adapter=True):
        from pokerag.llm import trace_recorder

        recorder = trace_recorder.current_recorder()
        call_id = None
        if recorder is not None:
            call_id = recorder.model_call(
                kind=trace_recorder.current_kind(),
                messages=list(messages),
                raw_output=json.dumps({"answer": "ok", "citations": [], "abstain": False}),
                model_id="fake",
                revision="rev",
                tokenizer="tok",
                sampling={"temperature": 0.2},
                max_new_tokens=max_new_tokens or 512,
                adapter_available=False,
                adapter_requested=use_adapter,
                prompt_tokens=1,
                completion_tokens=1,
                duration_ms=1.0,
                parent_id=trace_recorder.current_parent(),
            )
        return Completion(
            text=json.dumps({"answer": "ok", "citations": [], "abstain": False}),
            prompt_tokens=1,
            completion_tokens=1,
            call_id=call_id,
        )


def test_event_order_and_parent_references() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=TraceBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: TracingRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)
    trace = recorder.trace

    names = [event.name for event in trace.events]
    first = [index for index, name in enumerate(names) if name == "retrieval_attempt"]
    assert len(first) == 2 and first[0] < first[1]
    ids = {event.event_id for event in trace.events}
    for event in trace.events:
        assert event.parent_id is None or event.parent_id in ids
    generation = next(event for event in trace.events if event.name == "generation")
    model_calls = [call for call in trace.generation_calls]
    assert model_calls and all(call.parent_id in (None, generation.event_id) for call in model_calls)
    call_ids = {call.call_id for call in trace.generation_calls}
    for attempt in trace.verification_attempts:
        assert attempt.model_call_id is None or attempt.model_call_id in call_ids


def test_failed_generation_has_single_error_event() -> None:
    ladder, prompts, config = config_for("B4")

    class Broken:
        name = "broken"

        def generate(self, question, evidence):
            raise RuntimeError("boom")

    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: TracingRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    engine._generator = lambda _name: Broken()  # type: ignore[assignment]
    recorder = engine.start_trace("B4")
    with __import__("pytest").raises(RuntimeError):
        engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    generation = [event for event in recorder.trace.events if event.name == "generation"]
    assert len(generation) == 1
    assert generation[0].status == "error"
    assert recorder.trace.status == "error"


def test_active_timing_excludes_inter_pass_gap() -> None:
    import time as clock

    from pokerag.llm.execution import (
        ExecutionPipeline,
        GeneratorFactory,
        RetrievalPipeline,
    )
    from pokerag.llm.sufficiency import TitleMatcher

    ladder, prompts, config = config_for("B4")
    matcher = TitleMatcher.from_snapshot(SNAPSHOT)
    pipeline = ExecutionPipeline(
        RetrievalPipeline(lambda _strategy: TracingRetriever(), TracingReranker(), matcher),
        GeneratorFactory(ladder, ROOT),
    )
    recorder = TraceRecorder(
        variant="B4", canonical=True, effective_config=config.model_dump(), query_id="q"
    )

    class Generator:
        name = "fake"

        def generate(self, question, evidence):
            return Answer(text="ok", cited_chunk_ids=(evidence[0].chunk_id,) if evidence else ())

    result, _ = pipeline.retrieve_stage(
        "What type is Cloyster?", config, recorder=recorder
    )
    clock.sleep(0.25)
    pipeline.generate_stage(
        "What type is Cloyster?", result, Generator(), config, recorder=recorder
    )
    timing = recorder.trace.run_timing
    assert timing["active_ms"] < timing["elapsed_wall_ms"] - 200
    assert timing["retrieval_ms"] > 0
    assert timing["generation_ms"] >= 0


def test_trace_disabled_does_not_build_observers(monkeypatch) -> None:
    import pokerag.llm.execution as execution_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("observer tidak boleh dibuat saat tracing mati")

    monkeypatch.setattr(execution_module, "RetrievalObserver", forbidden)
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: TracingRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    result = engine.execute("B4", "What type is Cloyster?")
    assert result.retrieval.hits


def test_api_records_display_fallback_separately() -> None:
    class Silent:
        name = "silent"

        def generate(self, question, evidence):
            return Answer(text="Jawaban tanpa sitasi.", cited_chunk_ids=())

    from fastapi.testclient import TestClient

    app = create_app(
        config_path=SERVE,
        retrievers={"heading": TracingRetriever()},
        generator=Silent(),
        reranker=TracingReranker(),
        variant_name="B4",
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={"message": "What type is Cloyster?", "include_trace": True},
        )
    payload = response.json()
    assert payload["message"]["citations"]
    detail = payload["trace"]["citations_detail"]
    assert detail["model"] == []
    assert detail["display_fallback"]


def test_instrumentation_error_marks_trace_incomplete() -> None:
    recorder = TraceRecorder(
        variant="B4", canonical=True, effective_config={}, query_id="q"
    )
    recorder.instrumentation_error("model_call instrumentation failed: RuntimeError")
    assert recorder.trace.complete is False
    assert recorder.trace.instrumentation_errors


class FailingRetriever(TracingRetriever):
    def __init__(self, fail_on: str) -> None:
        super().__init__()
        self.fail_on = fail_on

    def search(self, query, mode="hybrid", top_k=5, filters=None, observer=None):
        if self.fail_on == "initial" or (self.fail_on == "retry" and top_k > 20):
            raise RuntimeError("retrieval down")
        return super().search(query, mode, top_k, filters, observer)


class DelayedRetriever(TracingRetriever):
    def __init__(self) -> None:
        super().__init__()
        self.phase = 0

    def search(self, query, mode="hybrid", top_k=5, filters=None, observer=None):
        import time as clock

        self.phase += 1
        clock.sleep(0.06 if top_k <= 20 else 0.12)
        return super().search(query, mode, top_k, filters, observer)


def test_attempt_event_durations_follow_attempt_traces() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: DelayedRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    events = [event for event in recorder.trace.events if event.name == "retrieval_attempt"]
    attempts = recorder.trace.attempts
    assert len(events) == len(attempts) == 2
    assert events[0].seq < events[1].seq
    for event, attempt in zip(events, attempts):
        assert event.status == "completed"
        assert abs((event.timing.duration_ms or 0) - (attempt.timing.duration_ms or 0)) < 20
    assert (events[1].timing.duration_ms or 0) > (events[0].timing.duration_ms or 0)


def test_initial_retrieval_failure_closes_open_events() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: FailingRetriever("initial"),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    with __import__("pytest").raises(RuntimeError):
        engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    statuses = {(event.name, event.status) for event in recorder.trace.events}
    assert ("retrieval", "error") in statuses
    assert ("retrieval_attempt", "error") in statuses
    assert all(event.status != "running" for event in recorder.trace.events)
    assert sum(1 for event in recorder.trace.events if event.name == "retrieval") == 1


def test_retry_failure_closes_retry_attempt_event() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: FailingRetriever("retry"),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    with __import__("pytest").raises(RuntimeError):
        engine.execute("B4", "What type is Cloyster?", recorder=recorder)

    attempts = [event for event in recorder.trace.events if event.name == "retrieval_attempt"]
    assert [event.status for event in attempts] == ["completed", "error"]
    assert all(event.status != "running" for event in recorder.trace.events)
    assert any(event.name == "retrieval" and event.status == "error" for event in recorder.trace.events)


def test_no_unfinished_events_after_success() -> None:
    ladder, prompts, config = config_for("B4")
    engine = VariantEngine(
        ladder=ladder,
        root=ROOT,
        retrieval=load_retrieval_config(SERVE),
        base=FakeBase(),  # type: ignore[arg-type]
        retriever_for=lambda _strategy: TracingRetriever(),
        reranker=TracingReranker(),
    )
    engine.set_snapshot(SNAPSHOT)
    recorder = engine.start_trace("B4")
    engine.execute("B4", "What type is Cloyster?", recorder=recorder)
    assert all(event.status != "running" for event in recorder.trace.events)
