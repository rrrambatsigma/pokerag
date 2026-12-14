from __future__ import annotations

import json
from pathlib import Path

from pokerag.eval.agreement import agreement


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_agreement_ignores_adjudicator_and_uses_pair_rows(tmp_path: Path) -> None:
    path = tmp_path / "qrels.jsonl"
    write_rows(path, [
        {"query_id": "q1", "chunk_id": "c1", "annotator": "J", "relevance_level": 2, "annotator_levels": {"A": 2, "B": 2}},
        {"query_id": "q2", "chunk_id": "c2", "annotator": "J", "relevance_level": 0, "annotator_levels": {"A": 0, "B": 1}},
        {"query_id": "q3", "chunk_id": "c3", "annotator": "J", "relevance_level": 1, "annotator_levels": {"A": 1, "B": 0}},
        {"query_id": "q4", "chunk_id": "c4", "annotator": "J", "relevance_level": 0, "annotator_levels": {"A": 0, "B": 0}},
    ])
    report = agreement(path, dataset="core")
    assert report["rows_used"] == 4
    assert report["raw_agreement"] == 0.5
    assert report["cohen_kappa_unweighted"] == 0.2
    assert report["disagreement_pairs"] == {"0-1": 2}
    assert len(report["disagreements_by_query"]) == 2
