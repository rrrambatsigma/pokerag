"""Runner wiring with fake retrieval and generation (no GPU, no index)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerag.llm.base import Answer
from pokerag.llm.runner import run_variant
from dataclasses import replace

from pokerag.retrieval.types import Hit

ROOT = Path(__file__).resolve().parents[2]
LADDER = ROOT / "configs" / "ladder.yaml"


class LowScoreReranker:
    name = "fake-rerank"

    def __init__(self, score: float = 0.1) -> None:
        self.score = score
        self.calls = 0

    def rerank(self, query, hits, top_k):
        self.calls += 1
        return [
            replace(item, score=self.score, rank=index + 1, source="rerank")
            for index, item in enumerate(list(hits)[:top_k])
        ]


def test_b4_retries_then_generates_when_evidence_stays_insufficient(
    tmp_path: Path,
) -> None:
    generator = FakeGenerator()
    reranker = LowScoreReranker()
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=generator,
        retriever=SufficiencyRetriever(),
        reranker=reranker,
    )

    prediction = json.loads(
        (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert prediction["abstained"] is False
    assert prediction["retrieval"]["retry_triggered"] is True
    assert prediction["sufficiency"] == 0.1
    assert reranker.calls == 2
    assert generator.calls == ["What type is Cloyster?"]


def query_file(tmp_path: Path) -> Path:
    path = tmp_path / "queries.csv"
    path.write_text(
        "query_id,text,slice\nq1,What type is Cloyster?,single_hop\n"
        "q2,What is the catch rate of Pikachu?,single_hop\n",
        encoding="utf-8",
    )
    return path


def hit() -> Hit:
    return Hit(
        chunk_id="c1",
        score=0.9,
        rank=1,
        source="hybrid",
        doc_id="bulba:0000091",
        text="Cloyster is Water/Ice.",
        heading_path=["Biology"],
        char_start=100,
        char_end=160,
        url="https://example.invalid",
    )


class FakeRetriever:
    index_version = "idx123"
    strategy = "fixed"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []
        self.filters: list[object] = []
        self.closed = False

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        filters=None,
    ) -> list[Hit]:
        self.calls.append((query, mode, top_k))
        self.filters.append(filters)
        return [hit()]

    def close(self) -> None:
        self.closed = True


class FakeGenerator:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.evidence_sizes: list[int] = []

    def generate(self, question: str, evidence) -> Answer:
        self.calls.append(question)
        self.evidence_sizes.append(len(evidence))
        return Answer(
            text="Cloyster is Water/Ice.",
            cited_chunk_ids=(evidence[0].chunk_id,) if evidence else (),
            abstained=False,
            prompt_tokens=100,
            completion_tokens=20,
        )


def test_runner_writes_predictions_and_manifest(tmp_path: Path) -> None:
    retriever = FakeRetriever()
    generator = FakeGenerator()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B2",
        queries_path=query_file(tmp_path),
        run_index=0,
        limit=1,
        out_root=tmp_path / "runs",
        generator=generator,
        retriever=retriever,
    )

    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert run_dir.name == "B2-r00"
    assert retriever.calls[0][0] == "warmup"
    assert retriever.calls[-1] == ("What type is Cloyster?", "dense", 5)
    assert predictions[0]["query_id"] == "q1"
    assert predictions[0]["citations"][0] == {
        "chunkId": "c1",
        "docId": "bulba:0000091",
        "charStart": 100,
        "charEnd": 160,
    }
    assert manifest["mode"] == "dense"
    assert manifest["extra"]["dense_search"] == "exact"
    assert manifest["index_version"] == "idx123"
    assert manifest["summary"]["requests"] == 1
    assert manifest["summary"]["tokens"]["input_total"] == 100


def test_off_variant_skips_retrieval_and_marks_index_off(tmp_path: Path) -> None:
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B0",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["mode"] == "off"
    assert manifest["index_version"] == "off"
    assert manifest["extra"]["variant"] == "B0"


def test_run_index_must_fit_the_seed_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed"):
        run_variant(
            ladder_path=LADDER,
            variant_name="B0",
            queries_path=query_file(tmp_path),
            run_index=9,
            out_root=tmp_path / "runs",
            generator=FakeGenerator(),
        )


def test_unknown_variant_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="variant"):
        run_variant(
            ladder_path=LADDER,
            variant_name="B7",
            queries_path=query_file(tmp_path),
            out_root=tmp_path / "runs",
            generator=FakeGenerator(),
        )


class FakeReranker:
    name = "fake-rerank"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(self, query: str, hits, top_k: int):
        self.calls.append((query, len(hits), top_k))
        return list(reversed(hits))[:top_k]


def hits_three() -> list[Hit]:
    base = hit()
    return [
        base,
        Hit(
            chunk_id="c2",
            score=0.8,
            rank=2,
            source="hybrid",
            doc_id="bulba:0000092",
            text="Minun is Electric.",
            heading_path=["Biology"],
            char_start=10,
            char_end=20,
            url="",
        ),
        Hit(
            chunk_id="c3",
            score=0.7,
            rank=3,
            source="hybrid",
            doc_id="bulba:0000093",
            text="Plusle is Electric.",
            heading_path=["Biology"],
            char_start=30,
            char_end=40,
            url="",
        ),
    ]


class FakeRetrieverMany(FakeRetriever):
    def search(self, query: str, mode: str = "hybrid", top_k: int = 5) -> list[Hit]:
        self.calls.append((query, mode, top_k))
        return hits_three()[:top_k]


def test_b3_uses_candidates_and_reranks(tmp_path: Path) -> None:
    retriever = FakeRetrieverMany()
    reranker = FakeReranker()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B3",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        reranker=reranker,
    )

    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert retriever.calls[-1] == ("What type is Cloyster?", "hybrid", 20)
    assert reranker.calls == [("What type is Cloyster?", 3, 5)]
    assert predictions[0]["citations"][0]["chunkId"] == "c3"
    assert manifest["extra"]["rerank"] is True
    assert manifest["extra"]["reranker_model"] == "BAAI/bge-reranker-v2-m3"


def test_no_rerank_override_skips_reranker(tmp_path: Path) -> None:
    retriever = FakeRetrieverMany()
    reranker = FakeReranker()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B3",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        reranker=reranker,
        rerank=False,
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert retriever.calls[-1] == ("What type is Cloyster?", "hybrid", 5)
    assert reranker.calls == []
    assert manifest["extra"]["rerank"] is False


def test_mode_override_changes_retrieval_and_manifest(tmp_path: Path) -> None:
    retriever = FakeRetriever()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B2",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        mode="bm25",
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert retriever.calls[-1] == ("What type is Cloyster?", "bm25", 5)
    assert manifest["mode"] == "bm25"
    assert manifest["extra"]["mode_override"] == "bm25"


def multi_query_file(tmp_path: Path) -> Path:
    path = tmp_path / "multi.csv"
    path.write_text(
        "query_id,text,slice\n"
        "q0002,Are Treecko and Mudkip both in the Monster egg group?,multi_hop\n",
        encoding="utf-8",
    )
    return path


def test_b4_planner_retrieves_each_entity(tmp_path: Path) -> None:
    retriever = FakeRetrieverMany()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=multi_query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        rerank=False,
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    queries = [call[0] for call in retriever.calls]

    assert "What egg group is Treecko?" in queries
    assert "What egg group is Mudkip?" in queries
    assert manifest["extra"]["planner"] is True


class SufficiencyRetriever(FakeRetriever):
    def search(self, query: str, mode: str = "hybrid", top_k: int = 5) -> list[Hit]:
        self.calls.append((query, mode, top_k))
        count = 1 if top_k <= 20 else 3
        return [replace(hit(), chunk_id=f"c{index}", rank=index + 1) for index in range(count)]


class RetryReranker:
    name = "fake-rerank"

    def __init__(self, first: float, after_retry: float) -> None:
        self.first = first
        self.after_retry = after_retry
        self.calls = 0

    def rerank(self, query, hits, top_k):
        self.calls += 1
        score = self.first if self.calls == 1 else self.after_retry
        return [replace(item, score=score, rank=index + 1, source="rerank") for index, item in enumerate(list(hits)[:top_k])]


def test_b4_retries_retrieval_once_when_evidence_is_insufficient(tmp_path: Path) -> None:
    retriever = SufficiencyRetriever()
    reranker = RetryReranker(first=0.2, after_retry=0.9)

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        run_index=0,
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        reranker=reranker,
    )

    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert predictions[0]["retried"] is True
    assert predictions[0]["sufficiency"] == 0.9
    assert predictions[0]["sufficiency_titles"] == ["cloyster"]
    assert reranker.calls == 2
    assert any(call[2] == 40 for call in retriever.calls)
    assert manifest["extra"]["sufficiency_retried"] == 1
    assert manifest["extra"]["sufficiency_threshold"] == 0.6


def test_b4_does_not_retry_when_evidence_is_sufficient(tmp_path: Path) -> None:
    retriever = SufficiencyRetriever()
    reranker = RetryReranker(first=0.9, after_retry=0.9)

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        run_index=0,
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        reranker=reranker,
    )

    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert predictions[0]["retried"] is False
    assert reranker.calls == 1


def test_b6_manifest_records_tools_and_policy(tmp_path: Path) -> None:
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B6",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=FakeRetriever(),
        reranker=FakeReranker(),
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    prediction = json.loads(
        (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )

    assert manifest["extra"]["tools"] == ["document_version", "generation_check"]
    assert manifest["extra"]["tool_policy"]["max_calls"] == 2
    assert prediction["tool_trace"] == []


def filtered_query_file(tmp_path: Path) -> Path:
    path = tmp_path / "filtered.jsonl"
    path.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "text": "Which Fire-type from Generation I?",
                "filter": {"types": ["fire"], "generation": 1},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_runner_forwards_query_filters_and_records_them(tmp_path: Path) -> None:
    retriever = FakeRetriever()
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B3",
        queries_path=filtered_query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        reranker=FakeReranker(),
    )

    filters = retriever.filters[-1]
    assert filters is not None
    assert filters.types == ("fire",)
    assert filters.generations == (1,)

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["filters"] == {
        "q1": {"types": ["fire"], "generations": [1]}
    }


class WideRetriever:
    index_version = "idx123"
    strategy = "heading"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5, filters=None):
        self.calls.append((query, top_k))
        return [
            replace(hit(), chunk_id=f"c{index}", rank=index + 1)
            for index in range(12)
        ]

    def close(self) -> None:
        return None


def no_title_query_file(tmp_path: Path) -> Path:
    path = tmp_path / "no-title.csv"
    path.write_text(
        "query_id,text,slice\nq1,Describe the habitat of the creature in this passage.,single_hop\n",
        encoding="utf-8",
    )
    return path


def test_no_title_match_still_reaches_the_generator(tmp_path: Path) -> None:
    generator = FakeGenerator()
    reranker = RetryReranker(first=0.9, after_retry=0.9)

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=no_title_query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=generator,
        retriever=FakeRetriever(),
        reranker=reranker,
    )

    prediction = json.loads(
        (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert prediction["sufficiency"] == pytest.approx(0.45)
    assert prediction["retrieval"]["retry_triggered"] is True
    assert prediction["abstained"] is False
    assert generator.calls == ["Describe the habitat of the creature in this passage."]


def test_retry_runs_at_most_once(tmp_path: Path) -> None:
    retriever = SufficiencyRetriever()
    reranker = RetryReranker(first=0.1, after_retry=0.2)

    run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
        reranker=reranker,
    )

    retry_calls = [call for call in retriever.calls if call[2] == 40]
    assert len(retry_calls) == 1
    assert reranker.calls == 2


def test_final_evidence_budget_stays_five(tmp_path: Path) -> None:
    generator = FakeGenerator()
    retriever = WideRetriever()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=generator,
        retriever=retriever,
        reranker=RetryReranker(first=0.9, after_retry=0.9),
    )

    prediction = json.loads(
        (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert generator.evidence_sizes == [5]
    assert len(prediction["citations"]) <= 5
    query_calls = [call for call in retriever.calls if call[0] != "warmup"]
    assert [call[1] for call in query_calls] == [20]


def test_runner_uses_canonical_sufficiency(monkeypatch, tmp_path: Path) -> None:
    from pokerag.llm import execution as execution_module

    seen: list[str] = []
    real = execution_module.evidence_sufficiency

    def spy(hits, matcher, *, question):
        seen.append(question)
        return real(hits, matcher, question=question)

    monkeypatch.setattr(execution_module, "evidence_sufficiency", spy)

    run_variant(
        ladder_path=LADDER,
        variant_name="B4",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=SufficiencyRetriever(),
        reranker=RetryReranker(first=0.9, after_retry=0.9),
    )

    assert seen == ["What type is Cloyster?"]


def test_b2_does_not_forward_metadata_filters(tmp_path: Path) -> None:
    retriever = FakeRetriever()

    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B2",
        queries_path=filtered_query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=retriever,
    )

    assert retriever.filters[-1] is None
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["filters"] is None


def test_runner_writes_evidence_with_trace_disabled(tmp_path: Path) -> None:
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B2",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
        retriever=FakeRetriever(),
    )
    evidence = [
        json.loads(line)
        for line in (run_dir / "evidence.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert not (run_dir / "traces.jsonl").exists()
    assert evidence[0]["query_id"] == "q1"
    assert evidence[0]["retrieval_status"] == "retrieved"
    assert evidence[0]["final_evidence"][0]["chunk_id"] == "c1"
    assert "text" not in evidence[0]["final_evidence"][0]
    assert manifest["extra"]["evidence"]["count"] == 1


def test_b0_evidence_is_explicitly_skipped(tmp_path: Path) -> None:
    run_dir = run_variant(
        ladder_path=LADDER,
        variant_name="B0",
        queries_path=query_file(tmp_path),
        limit=1,
        out_root=tmp_path / "runs",
        generator=FakeGenerator(),
    )
    evidence = json.loads((run_dir / "evidence.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert evidence["retrieval_status"] == "skipped"
    assert evidence["final_evidence"] == []
    assert evidence["index_version"] is None


@pytest.mark.parametrize("repairs,abstained", [(0, False), (1, False), (1, True), (2, False)])
def test_request_repair_count_matches_prediction(tmp_path, repairs, abstained):
    class RepairGenerator(FakeGenerator):
        def generate(self, question, evidence):
            return replace(super().generate(question, evidence),
                           repairs=repairs, abstained=abstained)

    run_dir = run_variant(
        ladder_path=LADDER, variant_name="B4",
        queries_path=query_file(tmp_path), limit=1,
        out_root=tmp_path / "runs", generator=RepairGenerator(), trace_enabled=True,
        retriever=FakeRetriever(), reranker=FakeReranker(),
    )
    prediction = json.loads((run_dir / "predictions.jsonl").read_text().splitlines()[0])
    request = json.loads((run_dir / "requests.jsonl").read_text().splitlines()[0])
    trace = json.loads((run_dir / "traces.jsonl").read_text().splitlines()[0])
    assert prediction["repairs"] == request["repairs"] == trace["answer"]["repairs"] == repairs
    assert prediction["abstained"] == request["abstained"] == abstained
