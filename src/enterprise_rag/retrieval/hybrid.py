"""Hybrid retrieval with deterministic weighted reciprocal-rank fusion."""

from __future__ import annotations

from enterprise_rag.retrieval.base import RetrievalResult, Retriever


class HybridRetriever:
    """Fuse two project retrievers without depending on backend-specific APIs."""

    def __init__(
        self,
        bm25_retriever: Retriever,
        dense_retriever: Retriever,
        *,
        top_k: int = 3,
        candidate_k: int | None = None,
        weights: tuple[float, float] = (0.5, 0.5),
        rrf_k: int = 60,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if candidate_k is not None and candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        if len(weights) != 2 or any(weight < 0 for weight in weights):
            raise ValueError("weights must contain two non-negative values")
        if sum(weights) <= 0:
            raise ValueError("at least one hybrid weight must be positive")
        if rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.top_k = top_k
        self.candidate_k = candidate_k or max(top_k * 4, top_k)
        self.weights = weights
        self.rrf_k = rrf_k

    def retrieve(
        self, query: str, *, top_k: int | None = None
    ) -> list[RetrievalResult]:
        effective_top_k = top_k if top_k is not None else self.top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be positive")
        candidate_k = max(self.candidate_k, effective_top_k)
        component_results = (
            self.bm25_retriever.retrieve(query, top_k=candidate_k),
            self.dense_retriever.retrieve(query, top_k=candidate_k),
        )

        scores: dict[str, float] = {}
        passages = {}
        component_ranks: dict[str, dict[str, int]] = {}
        first_seen: dict[str, int] = {}
        next_order = 0
        component_names = ("bm25", "dense")
        for component_name, weight, results in zip(
            component_names,
            self.weights,
            component_results,
            strict=True,
        ):
            seen_in_component: set[str] = set()
            for rank, result in enumerate(results, start=1):
                passage_id = result.passage.id
                if passage_id in seen_in_component:
                    continue
                seen_in_component.add(passage_id)
                passages.setdefault(passage_id, result.passage)
                if passage_id not in first_seen:
                    first_seen[passage_id] = next_order
                    next_order += 1
                scores[passage_id] = scores.get(passage_id, 0.0) + (
                    weight / (self.rrf_k + rank)
                )
                component_ranks.setdefault(passage_id, {})[component_name] = rank

        ranked_ids = sorted(
            scores,
            key=lambda passage_id: (-scores[passage_id], first_seen[passage_id]),
        )[:effective_top_k]
        return [
            RetrievalResult(
                passage=passages[passage_id],
                score=scores[passage_id],
                rank=rank,
                metadata={
                    "retriever": "hybrid",
                    "fusion": "weighted_rrf",
                    "weights": list(self.weights),
                    "rrf_k": self.rrf_k,
                    "component_ranks": component_ranks[passage_id],
                },
            )
            for rank, passage_id in enumerate(ranked_ids, start=1)
        ]
