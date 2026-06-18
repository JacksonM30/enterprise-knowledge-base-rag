from __future__ import annotations

import unittest

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.reranker import Reranker
from enterprise_rag.retrieval.reranking import RerankingRetriever
from enterprise_rag.retrieval.types import Passage
from enterprise_rag.runners.artifacts import reranking_trace_record


def _result(passage_id: str, rank: int) -> RetrievalResult:
    return RetrievalResult(
        passage=Passage(
            id=passage_id,
            title=passage_id,
            text=passage_id,
            metadata={"doc_id": "doc", "chunk_index": rank - 1},
        ),
        score=float(10 - rank),
        rank=rank,
    )


class RecordingRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.top_k_calls: list[int | None] = []

    def retrieve(self, query: str, *, top_k: int | None = None):
        del query
        self.top_k_calls.append(top_k)
        return self.results[:top_k]


class ReverseReranker(Reranker):
    def _rerank(self, query, candidates, *, top_n):
        del query
        return list(reversed(candidates))[:top_n]


class FailingReranker(Reranker):
    def _rerank(self, query, candidates, *, top_n):
        del query, candidates, top_n
        raise RuntimeError("reranker unavailable")


class RerankingRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = RecordingRetriever(
            [_result(f"chunk-{index}", index) for index in range(1, 7)]
        )

    def test_retrieves_candidates_then_reranks_final_top_k(self) -> None:
        retriever = RerankingRetriever(
            self.base,
            ReverseReranker(),
            candidate_k=5,
            top_k=2,
        )

        trace = retriever.retrieve_with_trace("query")

        self.assertEqual(self.base.top_k_calls, [5])
        self.assertEqual(len(trace.candidates), 5)
        self.assertEqual(
            [result.passage.id for result in trace.results],
            ["chunk-5", "chunk-4"],
        )
        self.assertEqual(trace.candidate_k, 5)
        self.assertEqual(trace.top_k, 2)
        self.assertGreaterEqual(trace.total_latency_ms, 0)

    def test_top_k_override_can_expand_candidate_request(self) -> None:
        retriever = RerankingRetriever(
            self.base,
            ReverseReranker(),
            candidate_k=3,
            top_k=2,
        )

        results = retriever.retrieve("query", top_k=4)

        self.assertEqual(self.base.top_k_calls, [4])
        self.assertEqual(len(results), 4)

    def test_errors_surface_by_default(self) -> None:
        retriever = RerankingRetriever(
            self.base,
            FailingReranker(),
            candidate_k=5,
            top_k=2,
        )

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            retriever.retrieve("query")

    def test_optional_fallback_preserves_first_stage_order(self) -> None:
        retriever = RerankingRetriever(
            self.base,
            FailingReranker(),
            candidate_k=5,
            top_k=2,
            fallback_on_error=True,
        )

        trace = retriever.retrieve_with_trace("query")

        self.assertEqual(
            [result.passage.id for result in trace.results],
            ["chunk-1", "chunk-2"],
        )
        self.assertEqual(trace.rerank.status, "fallback")
        self.assertEqual(trace.rerank.error["type"], "RuntimeError")
        self.assertTrue(
            all(
                result.metadata["rerank_status"] == "fallback"
                for result in trace.results
            )
        )

    def test_trace_can_be_serialized_for_artifacts(self) -> None:
        retriever = RerankingRetriever(
            self.base,
            ReverseReranker(),
            candidate_k=5,
            top_k=2,
        )

        record = reranking_trace_record(
            retriever.retrieve_with_trace("query")
        )

        self.assertEqual(len(record["initial_candidates"]), 5)
        self.assertEqual(len(record["reranked_results"]), 2)
        self.assertEqual(record["reranker"]["status"], "success")
        self.assertIn("total", record["latency_ms"])
        self.assertEqual(
            record["reranked_results"][0]["metadata"]["doc_id"],
            "doc",
        )

    def test_rejects_candidate_k_smaller_than_default_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "candidate_k"):
            RerankingRetriever(
                self.base,
                ReverseReranker(),
                candidate_k=2,
                top_k=3,
            )


if __name__ == "__main__":
    unittest.main()
