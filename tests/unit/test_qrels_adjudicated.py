"""Regression tests for adjudicated qrels schema 3.0.

The original adapter read the old ``relevance`` field and treated every row
with a ``doc_id`` as relevant. Adjudicated exports instead carry
``relevance_level`` and a separate query summary row. These tests keep level-0
passages out of gold and let the summary row decide answerability.
"""

from __future__ import annotations

import json
from pathlib import Path

from pokerag.core.jsonl import write_jsonl
from pokerag.eval.qrels import QueryMeta, build_gold, load_gold, read_export, write_gold


def summary(query_id: str, answerable: bool) -> dict:
    return {
        "query_id": query_id,
        "chunk_id": None,
        "doc_id": None,
        "relevance_level": None,
        "answerable": answerable,
        "status": "done",
        "annotator": "A1",
    }


def passage(query_id: str, doc_id: str, level: int, answerable: bool, start: int = 0, end: int = 10) -> dict:
    return {
        "query_id": query_id,
        "chunk_id": f"{query_id}-{doc_id}-{level}",
        "doc_id": doc_id,
        "char_start": start,
        "char_end": end,
        "relevance_level": level,
        "answerable": answerable,
        "status": "done",
        "annotator": "A1",
    }


def test_level_zero_is_not_gold_and_summary_controls_answerability(tmp_path: Path) -> None:
    rows = [
        summary("q1", True),
        passage("q1", "d1", 2, True),
        passage("q1", "d2", 0, False),
        passage("q1", "d3", 1, False),
        summary("q2", False),
        passage("q2", "d4", 1, False),
    ]
    path = tmp_path / "adjudicated.jsonl"
    write_jsonl(path, rows)

    parsed = read_export(path)
    assert [row.level for row in parsed] == [0, 2, 0, 1, 0, 1]

    queries = {
        "q1": QueryMeta("q1", "one", "multi_hop"),
        "q2": QueryMeta("q2", "two", "unanswerable"),
    }
    golds = {gold.query_id: gold for gold in build_gold({"A1": parsed}, queries, policy="single", annotator="A1")}

    assert golds["q1"].answerable is True
    assert [doc.doc_id for doc in golds["q1"].gold] == ["d1", "d3"]
    assert [span.level for doc in golds["q1"].gold for span in doc.spans] == [2, 1]
    assert golds["q2"].answerable is False
    assert golds["q2"].gold == ()


def test_relevance_level_wins_over_legacy_relevance(tmp_path: Path) -> None:
    path = tmp_path / "mixed.jsonl"
    write_jsonl(
        path,
        [
            {
                "query_id": "q1",
                "doc_id": "d1",
                "char_start": 0,
                "char_end": 10,
                "relevance": 1,
                "relevance_level": 0,
                "answerable": True,
                "status": "done",
                "annotator": "A1",
            }
        ],
    )
    parsed = read_export(path)
    assert parsed[0].level == 0

    gold = build_gold(
        {"A1": parsed},
        {"q1": QueryMeta("q1", "one", "single_hop")},
        policy="single",
        annotator="A1",
    )[0]
    assert gold.gold == ()


def test_gold_roundtrip_keeps_graded_levels(tmp_path: Path) -> None:
    rows = [
        summary("q1", True),
        passage("q1", "d1", 2, True),
        passage("q1", "d2", 1, True),
    ]
    path = tmp_path / "adjudicated.jsonl"
    write_jsonl(path, rows)
    parsed = read_export(path)
    gold = build_gold(
        {"A1": parsed},
        {"q1": QueryMeta("q1", "one", "multi_hop")},
        policy="single",
        annotator="A1",
    )[0]

    out = tmp_path / "gold.jsonl"
    write_gold(out, [gold])
    raw = json.loads(out.read_text(encoding="utf-8").strip())
    assert raw["gold"][0]["levels"] == [2]
    assert raw["gold"][1]["levels"] == [1]

    loaded = load_gold(out)[0]
    assert [span.level for doc in loaded.gold for span in doc.spans] == [2, 1]
