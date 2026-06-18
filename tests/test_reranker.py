from __future__ import annotations

import unittest

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.reranker import Reranker
from enterprise_rag.retrieval.types import Passage


def _result(passage_id: str, rank: int) -> RetrievalResult:
    return RetrievalResult(
        passage=Passage(
            id=passage_id,
            title=passage_id,
            text=f"text for {passage_id}",
            metadata={"doc_id": "doc", "chunk_index": rank - 1},
        ),
        score=None,
        rank=rank,
    )


class ReverseReranker(Reranker):
    def _rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        *,
        top_n: int,
    ) -> list[RetrievalResult]:
        del query
        return list(reversed(candidates))[:top_n]


class TooManyResultsReranker(Reranker):
    def _rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        *,
        top_n: int,
    ) -> list[RetrievalResult]:
        del query, top_n
        return candidates


class RerankerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            _result("chunk-1", 1),
            _result("chunk-2", 2),
            _result("chunk-3", 3),
        ]

    def test_rerank_delegates_and_limits_results(self) -> None:
        results = ReverseReranker().rerank(
            "query",
            self.candidates,
            top_n=2,
        )

        self.assertEqual(
            [result.passage.id for result in results],
            ["chunk-3", "chunk-2"],
        )

    def test_top_n_is_capped_by_candidate_count(self) -> None:
        results = ReverseReranker().rerank(
            "query",
            self.candidates,
            top_n=10,
        )

        self.assertEqual(len(results), 3)

    def test_empty_candidates_do_not_call_provider(self) -> None:
        self.assertEqual(ReverseReranker().rerank("query", [], top_n=5), [])
        trace = ReverseReranker().rerank_with_trace("query", [], top_n=5).trace
        self.assertEqual(trace.status, "skipped")

    def test_non_positive_top_n_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_n"):
            ReverseReranker().rerank("query", self.candidates, top_n=0)

    def test_implementation_cannot_return_more_than_requested(self) -> None:
        with self.assertRaisesRegex(ValueError, "more results"):
            TooManyResultsReranker().rerank(
                "query",
                self.candidates,
                top_n=2,
            )


if __name__ == "__main__":
    unittest.main()
