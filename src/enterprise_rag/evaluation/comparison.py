"""Compare retrieval runs over the same question set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from enterprise_rag.evaluation.retrieval import DEFAULT_RECALL_KS


COMPARISON_SCHEMA_VERSION = "enterprise_retrieval_comparison_v1"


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
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "baseline": {
            "retriever": baseline_summary["retriever"],
            "schema_version": baseline_summary.get("schema_version"),
            "results_path": str(baseline_results_path),
        },
        "candidate": {
            "retriever": candidate_summary["retriever"],
            "schema_version": candidate_summary.get("schema_version"),
            "results_path": str(candidate_results_path),
        },
        "question_count": len(baseline_records),
        "metric_deltas": {
            "mrr": float(candidate_summary["mrr"]) - float(baseline_summary["mrr"]),
        },
        "changes": {},
        "ranking_overlap": {},
    }
    for k in recall_ks:
        summary_metrics = (
            f"document_hit_rate_at_{k}",
            f"mean_document_recall_at_{k}",
            f"all_expected_documents_hit_rate_at_{k}",
        )
        for metric_name in summary_metrics:
            comparison["metric_deltas"][metric_name] = (
                float(candidate_summary[metric_name])
                - float(baseline_summary[metric_name])
            )

        comparison["changes"][f"at_{k}"] = {
            "document_hit": _boolean_changes(
                baseline_records,
                candidate_records,
                metric_name=f"document_hit_at_{k}",
                improved_label="fixed_question_ids",
                regressed_label="regressed_question_ids",
            ),
            "document_recall": _numeric_changes(
                baseline_records,
                candidate_records,
                metric_name=f"document_recall_at_{k}",
            ),
            "all_expected_documents_hit": _boolean_changes(
                baseline_records,
                candidate_records,
                metric_name=f"all_expected_documents_hit_at_{k}",
                improved_label="completed_question_ids",
                regressed_label="lost_question_ids",
            ),
        }
        comparison["ranking_overlap"][f"at_{k}"] = _ranking_overlap(
            baseline_records,
            candidate_records,
            k=k,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return comparison


def _ranking_overlap(
    baseline_records: dict[str, dict[str, Any]],
    candidate_records: dict[str, dict[str, Any]],
    *,
    k: int,
) -> dict[str, Any]:
    per_question: dict[str, Any] = {}
    passage_jaccards: list[float] = []
    document_jaccards: list[float] = []
    zero_passage_overlap: list[str] = []
    for question_id in baseline_records:
        baseline = baseline_records[question_id]
        candidate = candidate_records[question_id]
        baseline_passages = _ranked_passage_ids(baseline, k=k)
        candidate_passages = _ranked_passage_ids(candidate, k=k)
        baseline_documents = {
            str(doc_id) for doc_id in baseline.get("retrieved_doc_ids", [])[:k]
        }
        candidate_documents = {
            str(doc_id) for doc_id in candidate.get("retrieved_doc_ids", [])[:k]
        }
        passage_overlap = baseline_passages & candidate_passages
        document_overlap = baseline_documents & candidate_documents
        passage_jaccard = _jaccard(baseline_passages, candidate_passages)
        document_jaccard = _jaccard(baseline_documents, candidate_documents)
        passage_jaccards.append(passage_jaccard)
        document_jaccards.append(document_jaccard)
        if not passage_overlap:
            zero_passage_overlap.append(question_id)
        per_question[question_id] = {
            "passage_overlap_count": len(passage_overlap),
            "passage_jaccard": passage_jaccard,
            "baseline_only_passage_ids": sorted(baseline_passages - candidate_passages),
            "candidate_only_passage_ids": sorted(candidate_passages - baseline_passages),
            "document_overlap_count": len(document_overlap),
            "document_jaccard": document_jaccard,
            "baseline_only_doc_ids": sorted(baseline_documents - candidate_documents),
            "candidate_only_doc_ids": sorted(candidate_documents - baseline_documents),
        }
    return {
        "mean_passage_jaccard": sum(passage_jaccards) / len(passage_jaccards),
        "mean_document_jaccard": sum(document_jaccards) / len(document_jaccards),
        "zero_passage_overlap_question_ids": zero_passage_overlap,
        "per_question": per_question,
    }


def _ranked_passage_ids(record: dict[str, Any], *, k: int) -> set[str]:
    return {
        str(passage["passage_id"])
        for passage in record.get("retrieved_passages", [])[:k]
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _boolean_changes(
    baseline_records: dict[str, dict[str, Any]],
    candidate_records: dict[str, dict[str, Any]],
    *,
    metric_name: str,
    improved_label: str,
    regressed_label: str,
) -> dict[str, list[str]]:
    improved: list[str] = []
    regressed: list[str] = []
    unchanged_true: list[str] = []
    unchanged_false: list[str] = []
    for question_id in baseline_records:
        baseline_value = bool(baseline_records[question_id]["metrics"][metric_name])
        candidate_value = bool(candidate_records[question_id]["metrics"][metric_name])
        if not baseline_value and candidate_value:
            improved.append(question_id)
        elif baseline_value and not candidate_value:
            regressed.append(question_id)
        elif baseline_value:
            unchanged_true.append(question_id)
        else:
            unchanged_false.append(question_id)
    return {
        improved_label: improved,
        regressed_label: regressed,
        "unchanged_true_question_ids": unchanged_true,
        "unchanged_false_question_ids": unchanged_false,
    }


def _numeric_changes(
    baseline_records: dict[str, dict[str, Any]],
    candidate_records: dict[str, dict[str, Any]],
    *,
    metric_name: str,
) -> dict[str, list[str]]:
    improved: list[str] = []
    regressed: list[str] = []
    unchanged: list[str] = []
    for question_id in baseline_records:
        baseline_value = float(baseline_records[question_id]["metrics"][metric_name])
        candidate_value = float(candidate_records[question_id]["metrics"][metric_name])
        if candidate_value > baseline_value:
            improved.append(question_id)
        elif candidate_value < baseline_value:
            regressed.append(question_id)
        else:
            unchanged.append(question_id)
    return {
        "improved_question_ids": improved,
        "regressed_question_ids": regressed,
        "unchanged_question_ids": unchanged,
    }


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
