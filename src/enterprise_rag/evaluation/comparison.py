"""Compare retrieval runs over the same question set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from enterprise_rag.evaluation.retrieval import DEFAULT_RECALL_KS


def compare_retrieval_runs(
    *,
    baseline_results_path: Path,
    candidate_results_path: Path,
    baseline_summary_path: Path,
    candidate_summary_path: Path,
    output_path: Path,
    recall_ks: Sequence[int] = DEFAULT_RECALL_KS,
) -> dict[str, Any]:
    """Compare candidate retrieval against a fixed baseline by question ID."""
    baseline_records = _load_jsonl_by_question(baseline_results_path)
    candidate_records = _load_jsonl_by_question(candidate_results_path)
    if baseline_records.keys() != candidate_records.keys():
        raise ValueError("Retrieval runs must contain the same question IDs")

    baseline_summary = _load_json(baseline_summary_path)
    candidate_summary = _load_json(candidate_summary_path)
    comparison: dict[str, Any] = {
        "baseline": {
            "retriever": baseline_summary["retriever"],
            "results_path": str(baseline_results_path),
        },
        "candidate": {
            "retriever": candidate_summary["retriever"],
            "results_path": str(candidate_results_path),
        },
        "question_count": len(baseline_records),
        "metric_deltas": {
            "mrr": float(candidate_summary["mrr"]) - float(baseline_summary["mrr"]),
        },
        "recall_changes": {},
    }
    for k in recall_ks:
        metric_name = f"document_recall_at_{k}"
        fixed: list[str] = []
        regressed: list[str] = []
        unchanged_hit: list[str] = []
        unchanged_miss: list[str] = []
        for question_id in baseline_records:
            baseline_hit = bool(baseline_records[question_id]["metrics"][metric_name])
            candidate_hit = bool(candidate_records[question_id]["metrics"][metric_name])
            if not baseline_hit and candidate_hit:
                fixed.append(question_id)
            elif baseline_hit and not candidate_hit:
                regressed.append(question_id)
            elif baseline_hit:
                unchanged_hit.append(question_id)
            else:
                unchanged_miss.append(question_id)
        comparison["metric_deltas"][metric_name] = (
            float(candidate_summary[metric_name]) - float(baseline_summary[metric_name])
        )
        comparison["recall_changes"][f"at_{k}"] = {
            "fixed_question_ids": fixed,
            "regressed_question_ids": regressed,
            "unchanged_hit_question_ids": unchanged_hit,
            "unchanged_miss_question_ids": unchanged_miss,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return comparison


def _load_jsonl_by_question(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            question_id = str(record["question"]["id"])
            if question_id in records:
                raise ValueError(f"{path}:{line_number}: duplicate question ID {question_id}")
            records[question_id] = record
    return records


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
