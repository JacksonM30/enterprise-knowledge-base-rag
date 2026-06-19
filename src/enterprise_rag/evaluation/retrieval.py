"""Document-level metrics for chunk retrieval artifacts."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Iterable, Sequence


DEFAULT_RECALL_KS = (1, 3, 5, 10)


def document_retrieval_metrics(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Iterable[str],
    *,
    recall_ks: Sequence[int] = DEFAULT_RECALL_KS,
) -> dict[str, Any]:
    """Calculate document hits over the ranked chunk result list."""
    expected = {str(doc_id) for doc_id in expected_doc_ids}
    if not expected:
        raise ValueError("expected_doc_ids must not be empty")
    if any(k <= 0 for k in recall_ks):
        raise ValueError("recall_ks must contain only positive values")

    first_relevant_rank = next(
        (
            rank
            for rank, doc_id in enumerate(retrieved_doc_ids, start=1)
            if doc_id in expected
        ),
        None,
    )
    metrics: dict[str, Any] = {
        f"document_recall_at_{k}": any(
            doc_id in expected for doc_id in retrieved_doc_ids[:k]
        )
        for k in recall_ks
    }
    metrics["first_relevant_rank"] = first_relevant_rank
    metrics["reciprocal_rank"] = (
        1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0
    )
    return metrics


def aggregate_retrieval_records(
    records: Sequence[dict[str, Any]],
    *,
    recall_ks: Sequence[int] = DEFAULT_RECALL_KS,
) -> dict[str, Any]:
    """Aggregate successful per-question retrieval artifact records."""
    successful = [record for record in records if record.get("error") is None]
    if not successful:
        raise ValueError("No successful retrieval records to aggregate")

    latencies = [float(record["latency_ms"]) for record in successful]
    summary: dict[str, Any] = {
        "question_count": len(records),
        "successful_question_count": len(successful),
        "error_count": len(records) - len(successful),
        "mrr": statistics.fmean(
            float(record["metrics"]["reciprocal_rank"]) for record in successful
        ),
        "query_latency_ms": {
            "mean": statistics.fmean(latencies),
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
        },
    }
    for k in recall_ks:
        metric_name = f"document_recall_at_{k}"
        summary[metric_name] = statistics.fmean(
            bool(record["metrics"][metric_name]) for record in successful
        )
        summary[f"missed_question_ids_at_{k}"] = [
            str(record["question"]["id"])
            for record in successful
            if not record["metrics"][metric_name]
        ]

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in successful:
        by_type[str(record["question"].get("type") or "unknown")].append(record)
    summary["question_type_breakdown"] = {
        question_type: _aggregate_group(group, recall_ks=recall_ks)
        for question_type, group in sorted(by_type.items())
    }
    return summary


def _aggregate_group(
    records: Sequence[dict[str, Any]],
    *,
    recall_ks: Sequence[int],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "question_count": len(records),
        "mrr": statistics.fmean(
            float(record["metrics"]["reciprocal_rank"]) for record in records
        ),
    }
    for k in recall_ks:
        metric_name = f"document_recall_at_{k}"
        result[metric_name] = statistics.fmean(
            bool(record["metrics"][metric_name]) for record in records
        )
    return result


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]
