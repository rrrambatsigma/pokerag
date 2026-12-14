from __future__ import annotations

from pokerag.eval.tools import score_tools


def test_tool_metrics_exact_arguments_and_unsafe() -> None:
    expected = {"t1": {"query_id": "t1", "expected_tool": "document_version", "expected_args": {"doc_id": "d1"}}}
    predictions = {
        "t1": {
            "tool_trace": [
                {"tool": "document_version", "arguments": {"doc_id": "d1"}, "authorized": True, "ok": True, "elapsed_ms": 1},
                {"tool": "other", "arguments": {}, "authorized": False, "ok": False, "elapsed_ms": 5000},
            ],
            "temporal": {"status": "match"},
            "abstained": False,
        }
    }
    result = score_tools(expected, predictions, max_calls=1, timeout_ms=2000)
    summary = result["summary"]
    assert summary["tool_selection_accuracy"] == 1.0
    assert summary["argument_accuracy_exact"] == 1.0
    assert summary["execution_success_rate"] == 1.0
    assert summary["unsafe_call_rate"] == 1.0
    assert summary["budget_violation_rate"] == 1.0
    assert summary["timeout_violation_rate"] == 1.0
    assert summary["temporal_match_rate"] == 1.0


def test_tool_metrics_extra_arguments_are_visible() -> None:
    expected = {"t1": {"query_id": "t1", "expected_tool": "document_version", "expected_args": {"doc_id": "d1"}}}
    predictions = {"t1": {"tool_trace": [{"tool": "document_version", "arguments": {"doc_id": "d1", "x": 1}, "authorized": True, "ok": True}]}}
    summary = score_tools(expected, predictions)["summary"]
    assert summary["argument_accuracy_exact"] == 0.0
    assert summary["argument_accuracy_subset"] == 1.0
