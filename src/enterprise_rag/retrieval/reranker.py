"""Provider-independent reranker interface and trace types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

from enterprise_rag.retrieval.base import RetrievalResult


@dataclass(frozen=True)
class RerankCallTrace:
    """Inspectable metadata for one reranker invocation."""

    provider: str
    model: str
    status: str
    latency_ms: float
    candidate_count: int
    result_count: int
    instruction: str | None = None
    total_tokens: int | None = None
    request_id: str | None = None
    error: dict[str, str] | None = None


@dataclass(frozen=True)
class RerankResponse:
    """Ranked candidates plus provider/runtime trace data."""

    results: tuple[RetrievalResult, ...]
    trace: RerankCallTrace


class Reranker(ABC):
    """Rerank a candidate list for one query.

    Provider implementations only need to implement ``_rerank``. The public
    method handles common input rules so API and local-model adapters behave
    consistently.
    """

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        *,
        top_n: int,
    ) -> list[RetrievalResult]:
        """Return at most ``top_n`` candidates ordered by reranker relevance."""
        return list(
            self.rerank_with_trace(
                query,
                candidates,
                top_n=top_n,
            ).results
        )

    def rerank_with_trace(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        *,
        top_n: int,
    ) -> RerankResponse:
        """Return reranked candidates with inspectable call metadata."""
        if top_n <= 0:
            raise ValueError("top_n must be greater than zero")
        if not candidates:
            return RerankResponse(
                results=(),
                trace=RerankCallTrace(
                    provider=self.provider_name,
                    model=self.model_name,
                    status="skipped",
                    latency_ms=0.0,
                    candidate_count=0,
                    result_count=0,
                    instruction=self.instruction,
                ),
            )

        effective_top_n = min(top_n, len(candidates))
        started_at = perf_counter()
        response = self._rerank_with_trace(
            query,
            list(candidates),
            top_n=effective_top_n,
        )
        if len(response.results) > effective_top_n:
            raise ValueError(
                "Reranker implementation returned more results than requested"
            )
        if response.trace.candidate_count != len(candidates):
            raise ValueError("Reranker trace candidate_count does not match input")
        if response.trace.result_count != len(response.results):
            raise ValueError("Reranker trace result_count does not match results")
        if response.trace.latency_ms < 0:
            raise ValueError("Reranker trace latency_ms cannot be negative")

        if response.trace.latency_ms == 0:
            response = RerankResponse(
                results=response.results,
                trace=replace(
                    response.trace,
                    latency_ms=(perf_counter() - started_at) * 1000,
                ),
            )
        return response

    def _rerank_with_trace(
        self,
        query: str,
        candidates: list[RetrievalResult],
        *,
        top_n: int,
    ) -> RerankResponse:
        """Run a simple implementation and add generic trace information."""
        started_at = perf_counter()
        results = self._rerank(query, candidates, top_n=top_n)
        return RerankResponse(
            results=tuple(results),
            trace=RerankCallTrace(
                provider=self.provider_name,
                model=self.model_name,
                status="success",
                latency_ms=(perf_counter() - started_at) * 1000,
                candidate_count=len(candidates),
                result_count=len(results),
                instruction=self.instruction,
            ),
        )

    @property
    def provider_name(self) -> str:
        """Stable provider label used in artifacts."""
        return type(self).__name__

    @property
    def model_name(self) -> str:
        """Stable model label used in artifacts."""
        return type(self).__name__

    @property
    def instruction(self) -> str | None:
        """Optional task instruction sent to the reranker."""
        return None

    @abstractmethod
    def _rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        *,
        top_n: int,
    ) -> list[RetrievalResult]:
        """Implement scoring and ordering for simple rerankers."""


def reranked_result(
    candidate: RetrievalResult,
    *,
    rank: int,
    score: float,
    provider: str,
    model: str,
    candidate_index: int,
    extra_metadata: dict[str, Any] | None = None,
) -> RetrievalResult:
    """Create a reranked result while preserving first-stage provenance."""
    metadata = dict(candidate.metadata)
    metadata.update(
        {
            "reranker": provider,
            "reranker_model": model,
            "rerank_status": "success",
            "candidate_index": candidate_index,
            "initial_rank": candidate.rank,
            "initial_score": candidate.score,
            "rerank_score": score,
        }
    )
    if extra_metadata:
        metadata.update(extra_metadata)
    return RetrievalResult(
        passage=candidate.passage,
        score=score,
        rank=rank,
        metadata=metadata,
    )
