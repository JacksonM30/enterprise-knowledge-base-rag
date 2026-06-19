"""Shared paths and serializers for inspectable RAG artifacts."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.reranking import RerankingRetrievalTrace


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def retrieval_record(result: RetrievalResult) -> dict[str, Any]:
    """Serialize one result without mixing passage and retrieval metadata."""
    passage = result.passage
    return {
        "rank": result.rank,
        "score": result.score,
        "passage_id": passage.id,
        "doc_id": passage.metadata.get("doc_id"),
        "title": passage.title,
        "text": passage.text,
        "metadata": dict(passage.metadata),
        "retrieval_metadata": dict(result.metadata),
    }


def reranking_trace_record(trace: RerankingRetrievalTrace) -> dict[str, Any]:
    """Serialize both retrieval stages for evaluation and badcase inspection."""
    return {
        "query": trace.query,
        "candidate_k": trace.candidate_k,
        "top_k": trace.top_k,
        "initial_candidates": [
            retrieval_record(result) for result in trace.candidates
        ],
        "reranked_results": [
            retrieval_record(result) for result in trace.results
        ],
        "latency_ms": {
            "first_stage": trace.first_stage_latency_ms,
            "rerank": trace.rerank.latency_ms,
            "total": trace.total_latency_ms,
        },
        "reranker": asdict(trace.rerank),
    }


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate
