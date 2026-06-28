from __future__ import annotations

import unittest

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.types import Passage


class StaticRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self.calls: list[tuple[str, int | None]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append((query, top_k))
        selected = self.passages[:top_k]
        return [
            RetrievalResult(passage=passage, score=None, rank=rank)
            for rank, passage in enumerate(selected, start=1)
        ]


class HybridRetrieverTests(unittest.TestCase):
    def test_weighted_rrf_uses_generic_retrievers_and_records_component_ranks(
        self,
    ) -> None:
        a = _passage("a", "doc_a")
        b = _passage("b", "doc_b")
        c = _passage("c", "doc_c")
        d = _passage("d", "doc_d")
        bm25 = StaticRetriever([a, b, c])
        dense = StaticRetriever([b, d, a])
        retriever = HybridRetriever(
            bm25,
            dense,
            top_k=3,
            candidate_k=3,
            weights=(0.5, 0.5),
            rrf_k=60,
        )

        results = retriever.retrieve("rollback")

        self.assertEqual([result.passage.id for result in results], ["b", "a", "d"])
        self.assertEqual(bm25.calls, [("rollback", 3)])
        self.assertEqual(dense.calls, [("rollback", 3)])
        self.assertEqual(
            results[0].metadata["component_ranks"],
            {"bm25": 2, "dense": 1},
        )
        self.assertEqual(results[0].metadata["fusion"], "weighted_rrf")
        self.assertIsNotNone(results[0].score)

    def test_rrf_keeps_distinct_chunks_from_the_same_document(self) -> None:
        first = _passage("doc_a::chunk_0001", "doc_a")
        second = _passage("doc_a::chunk_0002", "doc_a")
        other = _passage("doc_b::chunk_0001", "doc_b")
        retriever = HybridRetriever(
            StaticRetriever([first, second]),
            StaticRetriever([other]),
            top_k=3,
            candidate_k=3,
            rrf_k=60,
        )

        results = retriever.retrieve("query")

        self.assertEqual(
            {result.passage.id for result in results},
            {first.id, second.id, other.id},
        )
        self.assertEqual(
            sum(result.passage.metadata["doc_id"] == "doc_a" for result in results),
            2,
        )

    def test_equal_rrf_scores_use_component_first_seen_order(self) -> None:
        bm25_only = _passage("bm25", "doc_a")
        dense_only = _passage("dense", "doc_b")
        retriever = HybridRetriever(
            StaticRetriever([bm25_only]),
            StaticRetriever([dense_only]),
            top_k=2,
            candidate_k=2,
            weights=(0.5, 0.5),
            rrf_k=60,
        )

        results = retriever.retrieve("query")

        self.assertEqual(
            [result.passage.id for result in results],
            ["bm25", "dense"],
        )


def _passage(passage_id: str, doc_id: str) -> Passage:
    return Passage(
        id=passage_id,
        text=f"text for {passage_id}",
        title=f"title for {passage_id}",
        metadata={"doc_id": doc_id, "source_type": "confluence"},
    )


if __name__ == "__main__":
    unittest.main()
