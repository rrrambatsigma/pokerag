from __future__ import annotations

import json
from pathlib import Path

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import write_json, write_jsonl
from pokerag.eval.golden_qa import validate_golden_qa
from pokerag.eval.qrels import GoldDoc, GoldQuery, GoldSpan, write_gold


def test_golden_qa_structure_and_source_evidence(tmp_path: Path) -> None:
    qrels = tmp_path / "qrels.jsonl"
    write_gold(qrels, [GoldQuery("q1", "one", "single_hop", True, (GoldDoc("d1", (GoldSpan(0, 10, level=1),)),), ("A",))])
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [
        {"query_id": "q1", "query_text": "one", "doc_id": "d1", "chunk_id": "c1", "char_start": 0, "char_end": 10, "relevance_level": 1, "answerable": True, "annotator": "A", "status": "done"},
    ])
    payload = {
        "kind": "test",
        "dataset": "core",
        "qrels_sha256": sha256_file(source),
        "tasks": [{
            "task_id": "gold-q1",
            "query_id": "q1",
            "question": "one",
            "expected_answerability": "answerable",
            "draft": "one",
            "evidence": [{"chunk_id": "c1", "doc_id": "d1", "level": 1}],
        }],
    }
    task = tmp_path / "task.json"
    write_json(task, payload)
    report = validate_golden_qa(task, qrels_path=qrels, source_qrels_path=source, dataset="core")
    assert report["ok"] is True
    assert report["annotation_status"] == "reference_draft_not_final"

    payload["tasks"][0]["evidence"][0]["doc_id"] = "d2"
    write_json(task, payload)
    report = validate_golden_qa(task, qrels_path=qrels, source_qrels_path=source, dataset="core")
    assert report["ok"] is False
    assert any("evidence" in str(problem) for problem in report["problems"])
