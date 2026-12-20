"""Structural validation for Golden QA reference-answer tasks.

A structural pass does not make the drafts final gold answers. Correctness and
faithfulness judgments are a separate, post-generation artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from pokerag.core.hashing import sha256_file
from pokerag.core.jsonl import read_json, read_jsonl
from pokerag.eval.qrels import load_gold, read_export


def _first_task(payload: Mapping[str, Any]) -> dict:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("payload tidak punya tasks")
    return dict(tasks[0])


def validate_golden_qa(
    task_path: str | Path,
    *,
    qrels_path: str | Path,
    dataset: str,
    source_qrels_path: str | Path | None = None,
    pool_path: str | Path | None = None,
) -> dict:
    task_path = Path(task_path)
    qrels_path = Path(qrels_path)
    source_qrels_path = Path(source_qrels_path) if source_qrels_path is not None else qrels_path
    payload = read_json(task_path)
    tasks = payload.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError(f"{task_path}: tasks bukan list")
    golds = {gold.query_id: gold for gold in load_gold(qrels_path)}
    source_rows = read_export(source_qrels_path)
    source_by_query: dict[str, list] = {}
    for row in source_rows:
        if row.chunk_id is not None:
            source_by_query.setdefault(row.query_id, []).append(row)
    problems: list[dict] = []
    task_ids: set[str] = set()
    query_ids: set[str] = set()
    answerable = 0
    unanswerable = 0
    level_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}

    if payload.get("dataset") != dataset:
        problems.append({"reason": "dataset payload tidak cocok", "value": payload.get("dataset")})
    declared = payload.get("qrels_sha256")
    source_hash = sha256_file(source_qrels_path)
    materialized_hash = sha256_file(qrels_path)
    if declared != source_hash:
        problems.append(
            {
                "reason": "qrels_sha256 tidak cocok dengan source qrels",
                "declared": declared,
                "actual": source_hash,
            }
        )
    if dataset == "complex" and pool_path is not None:
        pool = Path(pool_path)
        if payload.get("pool_sha256") != sha256_file(pool):
            problems.append({"reason": "pool_sha256 tidak cocok"})

    for index, raw in enumerate(tasks):
        task = dict(raw)
        task_id = str(task.get("task_id") or "")
        query_id = str(task.get("query_id") or "")
        if not task_id or not query_id:
            problems.append({"task": index, "reason": "task_id atau query_id kosong"})
            continue
        if task_id in task_ids:
            problems.append({"task": task_id, "reason": "task_id duplikat"})
        task_ids.add(task_id)
        if query_id in query_ids:
            problems.append({"task": task_id, "reason": "query_id duplikat"})
        query_ids.add(query_id)
        expected = str(task.get("expected_answerability") or "")
        if expected == "answerable":
            answerable += 1
        elif expected == "unanswerable":
            unanswerable += 1
        else:
            problems.append({"task": task_id, "reason": "expected_answerability tidak valid"})
        if not str(task.get("draft") or "").strip():
            problems.append({"task": task_id, "reason": "draft kosong"})
        gold = golds.get(query_id)
        if gold is None:
            problems.append({"task": task_id, "reason": "query tidak ada di qrels"})
            continue
        if expected == "answerable" and not gold.gold:
            problems.append({"task": task_id, "reason": "task answerable tanpa gold evidence"})
        evidence = task.get("evidence") or []
        if expected == "answerable" and not evidence:
            problems.append({"task": task_id, "reason": "task answerable tanpa evidence"})
        for item_index, item in enumerate(evidence):
            item = dict(item)
            chunk_id = item.get("chunk_id")
            level = item.get("level")
            if level not in (1, 2):
                problems.append(
                    {"task": task_id, "evidence": item_index, "reason": "level evidence bukan 1/2"}
                )
                continue
            level_counts[int(level)] += 1
            candidates = source_by_query.get(query_id, [])
            found = any(
                (chunk_id is None or str(row.chunk_id) == str(chunk_id))
                and str(row.doc_id) == str(item.get("doc_id"))
                and int(row.level) == int(level)
                for row in candidates
            )
            if not found:
                problems.append(
                    {
                        "task": task_id,
                        "evidence": item_index,
                        "chunk_id": chunk_id,
                        "reason": "evidence tidak cocok dengan source qrels",
                    }
                )
    if answerable + unanswerable != len(tasks):
        problems.append({"reason": "jumlah answerability tidak sama dengan task"})
    gold_answerable = sum(1 for gold in golds.values() if gold.answerable)
    if answerable != gold_answerable:
        problems.append(
            {
                "reason": "answerable task tidak sama dengan qrels",
                "task_answerable": answerable,
                "qrels_answerable": gold_answerable,
            }
        )
    return {
        "format": "pokerag-golden-qa-validation-v1",
        "dataset": dataset,
        "task_path": str(task_path),
        "task_sha256": sha256_file(task_path),
        "qrels_path": str(qrels_path),
        "qrels_sha256": materialized_hash,
        "source_qrels_path": str(source_qrels_path),
        "source_qrels_sha256": source_hash,
        "tasks": len(tasks),
        "answerable_tasks": answerable,
        "unanswerable_tasks": unanswerable,
        "evidence_levels": level_counts,
        "annotation_status": "reference_draft_not_final",
        "ok": not problems,
        "problems": problems,
    }
