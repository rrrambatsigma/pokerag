"""Generation metrics: abstention, citation precision/recall and judged answers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerag.eval.cli import load_judgments, load_predictions
from pokerag.eval.generation import (
    Judgment,
    Prediction,
    PredictionCitation,
    evaluate_generation,
    prediction_content_sha256,
    render_markdown,
    score_generation,
)
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan


def gold(
    query_id: str = "q1",
    *,
    answerable: bool = True,
    note: str = "",
    slice_name: str = "single_hop",
    docs: list[tuple[str, list[tuple[int, int]]]] | None = None,
) -> GoldQuery:
    docs = docs or [("d1", [(100, 150)])]
    return GoldQuery(
        query_id=query_id,
        query="question",
        slice=slice_name,
        answerable=answerable,
        gold=tuple(
            GoldDoc(doc_id=doc_id, spans=tuple(GoldSpan(s, e) for s, e in spans))
            for doc_id, spans in docs
        ),
        annotators=("A1",),
        note=note,
    )


def prediction(
    query_id: str = "q1",
    *,
    abstained: bool = False,
    citations: list[tuple[str, int, int]] | None = None,
) -> Prediction:
    citations = citations if citations is not None else [("d1", 100, 150)]
    return Prediction(
        query_id=query_id,
        text="Cloyster is Water/Ice.",
        abstained=abstained,
        citations=tuple(
            PredictionCitation(f"c{index}", doc_id, start, end)
            for index, (doc_id, start, end) in enumerate(citations)
        ),
    )


def test_supported_correct_requires_correct_and_supported() -> None:
    scores = score_generation(
        gold(), prediction(), Judgment("q1", correct=True, supported=True)
    )

    assert scores["supported_correct"] == 1.0
    assert scores["unsupported_correct"] == 0.0
    assert scores["citation_precision"] == 1.0
    assert scores["citation_recall"] == 1.0
    assert scores["false_refusal"] == 0.0


def test_correct_but_unsupported_is_flagged() -> None:
    scores = score_generation(
        gold(), prediction(), Judgment("q1", correct=True, supported=False)
    )

    assert scores["supported_correct"] == 0.0
    assert scores["unsupported_correct"] == 1.0


def test_false_refusal_on_answerable_query() -> None:
    scores = score_generation(
        gold(), prediction(abstained=True), Judgment("q1", correct=False, supported=False)
    )

    assert scores["false_refusal"] == 1.0
    assert scores["citation_precision"] == 0.0
    assert scores["supported_correct"] == 0.0


def test_unanswerable_abstention() -> None:
    scores = score_generation(
        gold(answerable=False, note="type (outside corpus)"),
        prediction(abstained=True, citations=[]),
    )

    assert scores["abstain_correct"] == 1.0
    assert scores["false_confident"] == 0.0
    assert scores["parametric_leak"] is None


def test_unanswerable_answered_correctly_is_parametric_leak() -> None:
    scores = score_generation(
        gold(answerable=False),
        prediction(citations=[]),
        Judgment("q1", correct=True, supported=False),
    )

    assert scores["false_confident"] == 1.0
    assert scores["abstain_correct"] == 0.0
    assert scores["parametric_leak"] == 1.0


def test_multi_document_citation_recall_and_precision() -> None:
    query = gold(docs=[("d1", [(100, 150)]), ("d2", [(200, 250)])], slice_name="multi_hop")
    pred = prediction(citations=[("d1", 120, 130), ("d2", 200, 260), ("d3", 0, 10)])

    scores = score_generation(query, pred, Judgment("q1", correct=True, supported=True))

    assert scores["citation_recall"] == 1.0
    assert scores["citation_precision"] == pytest.approx(2 / 3)


def test_missing_judgment_is_none_and_ignored_in_the_mean() -> None:
    answerable = gold("q1")
    unjudged = gold("q2")

    result = evaluate_generation(
        [answerable, unjudged],
        [prediction("q1"), prediction("q2")],
        judgments=[Judgment("q1", correct=True, supported=True)],
        execution_sha256="run-a",
        allow_legacy_judgments=True,
        legacy_execution_sha256="run-a",
    )

    assert result["judged"] == 1
    assert result["metrics"]["supported_correct"] == 1.0
    assert result["metrics"]["unsupported_correct"] == 0.0


def test_missing_predictions_are_counted() -> None:
    result = evaluate_generation([gold("q1"), gold("q2")], [prediction("q1")])

    assert result["missing"] == 1
    assert result["per_query"][0]["query_id"] == "q1"


def test_metrics_group_by_slice_and_note() -> None:
    golds = [
        gold("q1", answerable=False, note="type (outside corpus)", slice_name="unanswerable"),
        gold("q2", answerable=False, note="catch rate (outside corpus)", slice_name="unanswerable"),
        gold("q3", note="catch rate", slice_name="single_hop"),
    ]
    predictions = [
        prediction("q1", abstained=True, citations=[]),
        prediction("q2", citations=[]),
        prediction("q3"),
    ]
    result = evaluate_generation(golds, predictions)

    assert result["by_slice"]["unanswerable"]["queries"] == 2
    assert result["by_slice"]["unanswerable"]["metrics"]["abstain_correct"] == 0.5
    assert set(result["by_note"]) == {
        "type (outside corpus)",
        "catch rate (outside corpus)",
        "catch rate",
    }


def test_render_markdown_marks_missing_judgment_as_na() -> None:
    result = evaluate_generation([gold()], [prediction()])
    markdown = render_markdown(result, {"qrels": "x", "predictions": "y"})

    assert "n/a" in markdown
    assert "Generation evaluation" in markdown


def test_load_predictions_accepts_camel_case(tmp_path: Path) -> None:
    path = tmp_path / "preds.jsonl"
    path.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "text": "answer",
                "abstained": False,
                "citations": [
                    {"chunkId": "c1", "docId": "d1", "charStart": 10, "charEnd": 20}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    predictions = load_predictions(path)

    assert predictions[0].citations[0].chunk_id == "c1"
    assert predictions[0].citations[0].char_start == 10


def test_load_judgments_reads_optional_labels(tmp_path: Path) -> None:
    path = tmp_path / "judgments.jsonl"
    path.write_text(
        '{"query_id": "q1", "correct": true, "supported": false}\n'
        '{"query_id": "q2", "correct": null}\n',
        encoding="utf-8",
    )

    judgments = load_judgments(path)

    assert judgments[0].correct is True and judgments[0].supported is False
    assert judgments[1].correct is None


def test_answer_coverage_is_answerable_only() -> None:
    answerable = gold("q1")
    unanswerable = GoldQuery("q2", "none", "unanswerable", False, (), ("A1",))
    result = evaluate_generation(
        [answerable, unanswerable],
        [prediction("q1", abstained=False), prediction("q2", abstained=True, citations=[])],
    )
    assert result["answerable"] == 1
    assert result["answered_answerable"] == 1
    assert result["answer_coverage"] == 1.0


def test_judgment_binding_prevents_cross_seed_sharing() -> None:
    pred_a = prediction("q1")
    pred_b = prediction("q1")
    pred_b = Prediction("q1", text="A different answer.", abstained=False, citations=pred_b.citations)
    hash_a = prediction_content_sha256(pred_a)
    hash_b = prediction_content_sha256(pred_b)
    judgments = [
        Judgment("q1", correct=True, supported=True, execution_sha256="run-a", prediction_sha256=hash_a),
        Judgment("q1", correct=False, supported=False, execution_sha256="run-b", prediction_sha256=hash_b),
    ]
    result_a = evaluate_generation([gold("q1")], [pred_a], judgments, execution_sha256="run-a")
    result_b = evaluate_generation([gold("q1")], [pred_b], judgments, execution_sha256="run-b")
    assert result_a["judged"] == 1 and result_a["metrics"]["correct"] == 1.0
    assert result_b["judged"] == 1 and result_b["metrics"]["correct"] == 0.0
    mismatch = evaluate_generation([gold("q1")], [pred_a], judgments, execution_sha256="run-b")
    assert mismatch["judged"] == 0
    assert mismatch["unbound_judgments"] >= 1


def test_legacy_judgment_requires_explicit_binding() -> None:
    pred = prediction("q1")
    legacy = Judgment("q1", correct=True, supported=True)
    rejected = evaluate_generation([gold("q1")], [pred], [legacy], execution_sha256="run-a")
    accepted = evaluate_generation(
        [gold("q1")], [pred], [legacy], execution_sha256="run-a",
        allow_legacy_judgments=True, legacy_execution_sha256="run-a"
    )
    assert rejected["judged"] == 0
    assert accepted["judged"] == 1
    assert accepted["legacy_judgments"] == 1
    assert accepted["metrics"]["correct"] == 1.0
    assert accepted["metrics"]["supported"] == 1.0


def test_missing_judgment_denominators_are_explicit() -> None:
    result = evaluate_generation([gold("q1"), gold("q2")], [prediction("q1"), prediction("q2")], [])
    assert result["judgment_coverage"] == 0.0
    assert result["metric_denominators"]["correct"] == 0
    assert result["metric_denominators"]["answer_coverage"] == 2
    assert result["metrics"]["correct"] is None


def test_abstained_answer_without_judgment_is_not_a_supported_failure() -> None:
    scores = score_generation(gold(), prediction(abstained=True), None)
    assert scores["false_refusal"] == 1.0
    assert scores["correct"] is None
    assert scores["supported"] is None
    assert scores["supported_correct"] is None
    assert scores["unsupported_correct"] is None


def test_conflicting_duplicate_judgment_is_invalidated() -> None:
    pred = prediction("q1")
    digest = prediction_content_sha256(pred)
    judgments = [
        Judgment("q1", correct=True, supported=True, execution_sha256="run-a", prediction_sha256=digest),
        Judgment("q1", correct=False, supported=False, execution_sha256="run-a", prediction_sha256=digest),
    ]
    result = evaluate_generation([gold("q1")], [pred], judgments, execution_sha256="run-a")
    assert result["judged"] == 0
    assert result["duplicate_judgments"] == 1
    assert result["metrics"]["correct"] is None


def test_metric_denominators_match_non_null_scores() -> None:
    preds = [prediction("q1"), prediction("q2", abstained=True)]
    judgments = [Judgment("q1", correct=True, execution_sha256="run-a", prediction_sha256=prediction_content_sha256(preds[0]))]
    result = evaluate_generation([gold("q1"), gold("q2")], preds, judgments, execution_sha256="run-a")
    denominators = result["metric_denominators"]
    assert denominators["correct"] == 1
    assert denominators["supported"] == 0
    assert denominators["citation_precision"] == 2
    assert denominators["citation_recall"] == 2
    assert denominators["parametric_leak"] == 0
