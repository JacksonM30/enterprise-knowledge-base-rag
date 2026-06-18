"""Composable retrieve-then-rerank pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from enterprise_rag.retrieval.base import RetrievalResult, Retriever
from enterprise_rag.retrieval.reranker import (
    RerankCallTrace,
    Reranker,
    reranked_result,
)


@dataclass(frozen=True)
class RerankingRetrievalTrace:
    """First-stage and reranked outputs for one query."""

    query: str
    candidates: tuple[RetrievalResult, ...]
    results: tuple[RetrievalResult, ...]
    candidate_k: int
    top_k: int
    first_stage_latency_ms: float
    rerank: RerankCallTrace

    @property
    def total_latency_ms(self) -> float:
        return self.first_stage_latency_ms + self.rerank.latency_ms


class RerankingRetriever:
    """Wrap any retriever with a second-stage reranker."""

    def __init__(
        self,
        base_retriever: Retriever,
        reranker: Reranker,
        *,
        candidate_k: int = 20,
        top_k: int = 5,
        fallback_on_error: bool = False,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.fallback_on_error = fallback_on_error

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Return the reranked final results."""
        return list(self.retrieve_with_trace(query, top_k=top_k).results)

    def retrieve_with_trace(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> RerankingRetrievalTrace:
        """Return final results and both retrieval-stage traces."""
        effective_top_k = top_k if top_k is not None else self.top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        candidate_k = max(self.candidate_k, effective_top_k)

        started_at = perf_counter()
        candidates = self.base_retriever.retrieve(query, top_k=candidate_k)
        first_stage_latency_ms = (perf_counter() - started_at) * 1000

        rerank_started_at = perf_counter()
        try:
            response = self.reranker.rerank_with_trace(
                query,
                candidates,
                top_n=effective_top_k,
            )
            results = response.results
            rerank_trace = response.trace
        except Exception as exc:
            if not self.fallback_on_error:
                raise
            results = tuple(
                _fallback_result(candidate, rank=rank)
                for rank, candidate in enumerate(
                    candidates[:effective_top_k],
                    start=1,
                )
            )
            rerank_trace = RerankCallTrace(
                provider=self.reranker.provider_name,
                model=self.reranker.model_name,
                status="fallback",
                latency_ms=(perf_counter() - rerank_started_at) * 1000,
                candidate_count=len(candidates),
                result_count=len(results),
                instruction=self.reranker.instruction,
                error={
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            )

        return RerankingRetrievalTrace(
            query=query,
            candidates=tuple(candidates),
            results=tuple(results),
            candidate_k=candidate_k,
            top_k=effective_top_k,
            first_stage_latency_ms=first_stage_latency_ms,
            rerank=rerank_trace,
        )


def _fallback_result(
    candidate: RetrievalResult,
    *,
    rank: int,
) -> RetrievalResult:
    result = reranked_result(
        candidate,
        rank=rank,
        score=float(candidate.score) if candidate.score is not None else 0.0,
        provider="fallback",
        model="first_stage_order",
        candidate_index=rank - 1,
    )
    metadata = dict(result.metadata)
    metadata["rerank_status"] = "fallback"
    return RetrievalResult(
        passage=result.passage,
        score=candidate.score,
        rank=rank,
        metadata=metadata,
    )
