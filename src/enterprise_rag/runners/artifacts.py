"""Shared paths and serializers for inspectable RAG artifacts."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.reranking import RerankingRetrievalTrace
from enterprise_rag.retrieval.types import Passage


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


def retrieval_result_from_record(record: dict[str, Any]) -> RetrievalResult:
    """Restore one inspectable retrieval record without changing its ranking."""
    metadata = record.get("metadata")
    retrieval_metadata = record.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Retrieval record metadata must be an object")
    if not isinstance(retrieval_metadata, dict):
        raise ValueError("Retrieval record retrieval_metadata must be an object")
    passage_id = str(record.get("passage_id") or "").strip()
    if not passage_id:
        raise ValueError("Retrieval record is missing passage_id")
    rank = int(record["rank"])
    if rank <= 0:
        raise ValueError("Retrieval record rank must be positive")
    score = record.get("score")
    top_level_doc_id = record.get("doc_id")
    if top_level_doc_id is not None and str(metadata.get("doc_id")) != str(
        top_level_doc_id
    ):
        raise ValueError("Retrieval record doc_id does not match metadata")
    return RetrievalResult(
        passage=Passage(
            id=passage_id,
            title=str(record.get("title") or ""),
            text=str(record.get("text") or ""),
            metadata=dict(metadata),
        ),
        score=float(score) if score is not None else None,
        rank=rank,
        metadata=dict(retrieval_metadata),
    )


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
