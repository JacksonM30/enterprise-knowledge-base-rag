"""Metrics for comparing a frozen candidate pool with reranked results."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any, Sequence

from enterprise_rag.evaluation.retrieval import document_retrieval_metrics
from enterprise_rag.retrieval.base import RetrievalResult


def reranking_metrics(
    candidates: Sequence[RetrievalResult],
    reranked_results: Sequence[RetrievalResult],
    expected_doc_ids: Sequence[str],
    *,
    final_k: int = 5,
) -> dict[str, Any]:
    """Compare original and reranked top-k while preserving candidate coverage."""
    candidate_doc_ids = _doc_ids(candidates)
    initial_doc_ids = candidate_doc_ids[:final_k]
    reranked_doc_ids = _doc_ids(reranked_results)
    candidate = document_retrieval_metrics(
        candidate_doc_ids,
        expected_doc_ids,
        recall_ks=(final_k, len(candidates)),
    )
    initial = document_retrieval_metrics(
        initial_doc_ids,
        expected_doc_ids,
        recall_ks=(final_k,),
    )
    reranked = document_retrieval_metrics(
        reranked_doc_ids,
        expected_doc_ids,
        recall_ks=(final_k,),
    )
    initial_recall = float(initial[f"document_recall_at_{final_k}"])
    reranked_recall = float(reranked[f"document_recall_at_{final_k}"])
    candidate_recall = float(
        candidate[f"document_recall_at_{len(candidates)}"]
    )
    if reranked_recall > initial_recall:
        outcome = "fixed"
    elif reranked_recall < initial_recall:
        outcome = "regressed"
    elif candidate_recall == 0.0:
        outcome = "candidate_pool_miss"
    elif reranked_recall == 0.0:
        outcome = "eligible_but_missed"
    elif candidate_recall < 1.0:
        outcome = "preserved_partial_hit"
    else:
        outcome = "preserved_hit"
    return {
        "candidate_pool": candidate,
        "initial_top_k": initial,
        "reranked_top_k": reranked,
        "document_recall_delta": reranked_recall - initial_recall,
        "gold_chunk_hits_delta": (
            int(reranked[f"gold_chunk_hits_at_{final_k}"])
            - int(initial[f"gold_chunk_hits_at_{final_k}"])
        ),
        "outcome": outcome,
        "same_document_concentration": {
            "candidate_pool": _concentration(candidate_doc_ids),
            "initial_top_k": _concentration(initial_doc_ids),
            "reranked_top_k": _concentration(reranked_doc_ids),
        },
    }


def aggregate_reranking_records(
    records: Sequence[dict[str, Any]],
    *,
    final_k: int = 5,
) -> dict[str, Any]:
    """Aggregate successful reranking metrics and preserve failed question IDs."""
    successful = [record for record in records if record.get("error") is None]
    failed = [record for record in records if record.get("error") is not None]
    summary: dict[str, Any] = {
        "question_count": len(records),
        "successful_question_count": len(successful),
        "error_count": len(failed),
        "failed_question_ids": [record["question"]["id"] for record in failed],
    }
    outcomes = (
        "fixed",
        "regressed",
        "candidate_pool_miss",
        "eligible_but_missed",
        "preserved_partial_hit",
        "preserved_hit",
    )
    for outcome in outcomes:
        summary[f"{outcome}_question_ids"] = [
            record["question"]["id"]
            for record in successful
            if record["metrics"]["outcome"] == outcome
        ]
    if not successful:
        return summary

    summary.update(
        {
            "mean_candidate_document_recall_at_20": statistics.fmean(
                record["metrics"]["candidate_pool"]["document_recall_at_20"]
                for record in successful
            ),
            f"mean_initial_document_recall_at_{final_k}": statistics.fmean(
                record["metrics"]["initial_top_k"][
                    f"document_recall_at_{final_k}"
                ]
                for record in successful
            ),
            f"mean_reranked_document_recall_at_{final_k}": statistics.fmean(
                record["metrics"]["reranked_top_k"][
                    f"document_recall_at_{final_k}"
                ]
                for record in successful
            ),
            "mean_initial_mrr": statistics.fmean(
                record["metrics"]["initial_top_k"]["reciprocal_rank"]
                for record in successful
            ),
            "mean_reranked_mrr": statistics.fmean(
                record["metrics"]["reranked_top_k"]["reciprocal_rank"]
                for record in successful
            ),
            "rerank_latency_ms": {
                "mean": statistics.fmean(
                    record["trace"]["latency_ms"]["rerank"]
                    for record in successful
                ),
                "max": max(
                    record["trace"]["latency_ms"]["rerank"]
                    for record in successful
                ),
            },
        }
    )
    token_counts = [
        record["trace"]["reranker"].get("total_tokens")
        for record in successful
        if record["trace"]["reranker"].get("total_tokens") is not None
    ]
    summary["total_tokens"] = sum(token_counts) if token_counts else None
    return summary


def _doc_ids(results: Sequence[RetrievalResult]) -> list[str]:
    return [str(result.passage.metadata["doc_id"]) for result in results]


def _concentration(doc_ids: Sequence[str]) -> dict[str, Any]:
    counts = Counter(doc_ids)
    repeated = {doc_id: count for doc_id, count in counts.items() if count > 1}
    return {
        "unique_document_count": len(counts),
        "max_chunks_from_one_document": max(counts.values(), default=0),
        "repeated_document_counts": dict(sorted(repeated.items())),
    }
