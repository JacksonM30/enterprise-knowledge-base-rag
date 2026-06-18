from __future__ import annotations

import unittest

from enterprise_rag.model_clients.rerankers import (
    DashScopeReranker,
    RerankerRequestError,
)
from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.types import Passage


def _result(passage_id: str, rank: int, score: float | None) -> RetrievalResult:
    return RetrievalResult(
        passage=Passage(
            id=passage_id,
            title=f"Title {passage_id}",
            text=f"Body {passage_id}",
            metadata={"doc_id": "doc", "chunk_index": rank - 1},
        ),
        score=score,
        rank=rank,
        metadata={"retriever": "hybrid"},
    )


class RecordingTransport:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls: list[tuple] = []

    def __call__(self, url, headers, payload, timeout_seconds):
        self.calls.append((url, headers, payload, timeout_seconds))
        return self.response


class DashScopeRerankerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            _result("chunk-1", 1, 0.8),
            _result("chunk-2", 2, 0.6),
            _result("chunk-3", 3, 0.4),
        ]

    def test_maps_response_indexes_back_to_candidates(self) -> None:
        transport = RecordingTransport(
            {
                "object": "list",
                "results": [
                    {"index": 2, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.75},
                ],
                "model": "qwen3-rerank",
                "id": "request-1",
                "usage": {"total_tokens": 42},
            }
        )
        reranker = DashScopeReranker(
            api_key="test-key",
            transport=transport,
        )

        response = reranker.rerank_with_trace(
            "Which passage answers the question?",
            self.candidates,
            top_n=2,
        )

        self.assertEqual(
            [result.passage.id for result in response.results],
            ["chunk-3", "chunk-1"],
        )
        self.assertEqual([result.rank for result in response.results], [1, 2])
        self.assertEqual(response.results[0].score, 0.95)
        self.assertEqual(response.results[0].metadata["initial_rank"], 3)
        self.assertEqual(response.results[0].metadata["initial_score"], 0.4)
        self.assertEqual(response.results[0].metadata["candidate_index"], 2)
        self.assertEqual(response.trace.total_tokens, 42)
        self.assertEqual(response.trace.request_id, "request-1")
        self.assertEqual(response.trace.status, "success")

        _, headers, payload, timeout_seconds = transport.calls[0]
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(payload["model"], "qwen3-rerank")
        self.assertEqual(payload["top_n"], 2)
        self.assertEqual(
            payload["documents"][0],
            "Title: Title chunk-1\n\nBody chunk-1",
        )
        self.assertEqual(timeout_seconds, 30.0)

    def test_duplicate_passage_ids_are_mapped_by_position(self) -> None:
        duplicate_candidates = [
            self.candidates[0],
            RetrievalResult(
                passage=self.candidates[0].passage,
                score=0.1,
                rank=2,
            ),
        ]
        reranker = DashScopeReranker(
            api_key="test-key",
            transport=RecordingTransport(
                {"results": [{"index": 1, "relevance_score": 0.9}]}
            ),
        )

        result = reranker.rerank("query", duplicate_candidates, top_n=1)[0]

        self.assertEqual(result.metadata["candidate_index"], 1)
        self.assertEqual(result.metadata["initial_rank"], 2)

    def test_rejects_out_of_range_response_index(self) -> None:
        reranker = DashScopeReranker(
            api_key="test-key",
            transport=RecordingTransport(
                {"results": [{"index": 5, "relevance_score": 0.9}]}
            ),
        )

        with self.assertRaisesRegex(RerankerRequestError, "out of range"):
            reranker.rerank("query", self.candidates, top_n=1)

    def test_rejects_api_error_response(self) -> None:
        reranker = DashScopeReranker(
            api_key="test-key",
            transport=RecordingTransport(
                {"code": "InvalidApiKey", "message": "invalid key"}
            ),
        )

        with self.assertRaisesRegex(RerankerRequestError, "InvalidApiKey"):
            reranker.rerank("query", self.candidates, top_n=1)

    def test_requires_api_key(self) -> None:
        with self.assertRaises(EnvironmentError):
            DashScopeReranker(api_key="", api_key_env="MISSING_TEST_API_KEY")


if __name__ == "__main__":
    unittest.main()
