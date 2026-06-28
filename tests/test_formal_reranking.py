from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.evaluation.reranking import reranking_metrics
from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.reranker import Reranker, reranked_result
from enterprise_rag.retrieval.types import Passage
from enterprise_rag.runners.artifacts import (
    retrieval_record,
    retrieval_result_from_record,
)
from enterprise_rag.runners.build_formal_dense_index import (
    FORMAL_EMBEDDING_DIMENSIONS,
    FORMAL_EMBEDDING_MODEL,
)
from enterprise_rag.runners.run_formal_reranking import run_formal_reranking


class MappingReranker(Reranker):
    def __init__(
        self,
        mappings: dict[str, list[int]],
        *,
        failing_queries: set[str] | None = None,
    ) -> None:
        self.mappings = mappings
        self.failing_queries = failing_queries or set()
        self.calls: list[tuple[str, int, int]] = []

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-reranker"

    @property
    def instruction(self) -> str:
        return "rank evidence"

    def _rerank(self, query, candidates, *, top_n):
        self.calls.append((query, len(candidates), top_n))
        if query in self.failing_queries:
            raise RuntimeError("synthetic reranker failure")
        indexes = self.mappings[query][:top_n]
        return [
            reranked_result(
                candidates[index],
                rank=rank,
                score=1.0 - (rank - 1) * 0.1,
                provider=self.provider_name,
                model=self.model_name,
                candidate_index=index,
            )
            for rank, index in enumerate(indexes, start=1)
        ]


class FormalRerankingTests(unittest.TestCase):
    def test_retrieval_record_round_trip_preserves_dense_provenance(self) -> None:
        original = _candidate("chunk_01", "doc_1", rank=1)

        restored = retrieval_result_from_record(retrieval_record(original))

        self.assertEqual(restored, original)

    def test_smoke_runner_uses_frozen_top_20_and_reports_fixed_and_regressed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dense_dir = root / "dense"
            output_dir = root / "smoke"
            _write_dense_artifacts(
                dense_dir,
                [
                    _source_record("q_fixed", "fixed query", gold_rank=10),
                    _source_record("q_regressed", "regressed query", gold_rank=1),
                ],
            )
            reranker = MappingReranker(
                {
                    "fixed query": [9, 1, 2, 3, 4],
                    "regressed query": [1, 2, 3, 4, 5],
                }
            )

            result = run_formal_reranking(
                mode="smoke",
                dense_retrieval_dir=dense_dir,
                output_dir=output_dir,
                reranker=reranker,
                expected_source_question_count=2,
                expected_passage_count=20,
                smoke_question_ids=("q_fixed", "q_regressed"),
            )

            self.assertEqual(
                reranker.calls,
                [("fixed query", 20, 5), ("regressed query", 20, 5)],
            )
            self.assertEqual(result["fixed_question_ids"], ["q_fixed"])
            self.assertEqual(result["regressed_question_ids"], ["q_regressed"])
            records = _read_jsonl(output_dir / "results.jsonl")
            self.assertTrue(
                all(
                    len(row["trace"]["initial_candidates"]) == 20
                    for row in records
                )
            )
            self.assertTrue(
                all(
                    len(row["trace"]["reranked_results"]) == 5
                    for row in records
                )
            )
            self.assertEqual(records[0]["metrics"]["outcome"], "fixed")
            self.assertEqual(records[1]["metrics"]["outcome"], "regressed")

    def test_failure_is_recorded_without_fallback_and_next_question_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dense_dir = root / "dense"
            output_dir = root / "smoke"
            _write_dense_artifacts(
                dense_dir,
                [
                    _source_record("q_fail", "fail query", gold_rank=1),
                    _source_record("q_ok", "ok query", gold_rank=1),
                ],
            )
            reranker = MappingReranker(
                {"ok query": [0, 1, 2, 3, 4]},
                failing_queries={"fail query"},
            )

            result = run_formal_reranking(
                mode="smoke",
                dense_retrieval_dir=dense_dir,
                output_dir=output_dir,
                reranker=reranker,
                expected_source_question_count=2,
                expected_passage_count=20,
                smoke_question_ids=("q_fail", "q_ok"),
            )

            self.assertEqual(result["successful_question_count"], 1)
            self.assertEqual(result["error_count"], 1)
            records = _read_jsonl(output_dir / "results.jsonl")
            self.assertEqual(records[0]["trace"]["reranked_results"], [])
            self.assertEqual(records[0]["trace"]["reranker"]["status"], "error")
            self.assertIsNone(records[0]["metrics"])
            self.assertIsNone(records[1]["error"])

    def test_preflight_rejects_non_20_candidate_source_before_reranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dense_dir = root / "dense"
            record = _source_record("q_1", "query", gold_rank=1)
            record["retrieved_passages"] = record["retrieved_passages"][:19]
            _write_dense_artifacts(dense_dir, [record])
            reranker = MappingReranker({"query": [0, 1, 2, 3, 4]})

            with self.assertRaisesRegex(ValueError, "20 candidates"):
                run_formal_reranking(
                    mode="smoke",
                    dense_retrieval_dir=dense_dir,
                    output_dir=root / "output",
                    reranker=reranker,
                    expected_source_question_count=1,
                    expected_passage_count=20,
                    smoke_question_ids=("q_1",),
                )

            self.assertEqual(reranker.calls, [])

    def test_metrics_distinguish_candidate_miss_from_missed_promotion(self) -> None:
        candidates_without_gold = [
            _candidate(f"miss_{rank}", f"other_{rank}", rank=rank)
            for rank in range(1, 21)
        ]
        candidate_miss = reranking_metrics(
            candidates_without_gold,
            candidates_without_gold[:5],
            ["gold"],
        )
        candidates_with_low_gold = list(candidates_without_gold)
        candidates_with_low_gold[9] = _candidate("gold_chunk", "gold", rank=10)
        missed_promotion = reranking_metrics(
            candidates_with_low_gold,
            candidates_with_low_gold[:5],
            ["gold"],
        )

        self.assertEqual(candidate_miss["outcome"], "candidate_pool_miss")
        self.assertEqual(missed_promotion["outcome"], "eligible_but_missed")

    def test_short_provider_response_is_recorded_as_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dense_dir = root / "dense"
            _write_dense_artifacts(
                dense_dir,
                [_source_record("q_short", "short query", gold_rank=1)],
            )
            reranker = MappingReranker({"short query": [0, 1, 2]})

            result = run_formal_reranking(
                mode="smoke",
                dense_retrieval_dir=dense_dir,
                output_dir=root / "output",
                reranker=reranker,
                expected_source_question_count=1,
                expected_passage_count=20,
                smoke_question_ids=("q_short",),
            )

            self.assertEqual(result["successful_question_count"], 0)
            self.assertEqual(result["error_count"], 1)
            record = _read_jsonl(root / "output" / "results.jsonl")[0]
            self.assertIn("result count mismatch", record["error"]["message"])


def _source_record(
    question_id: str,
    question_text: str,
    *,
    gold_rank: int,
) -> dict:
    gold_doc_id = f"gold_{question_id}"
    candidates = [
        _candidate(
            f"{question_id}::chunk_{rank:04d}",
            gold_doc_id if rank == gold_rank else f"other_{question_id}_{rank}",
            rank=rank,
        )
        for rank in range(1, 21)
    ]
    return {
        "schema_version": "enterprise_retrieval_v1",
        "question": {
            "id": question_id,
            "text": question_text,
            "type": "basic",
            "expected_doc_ids": [gold_doc_id],
            "gold_answer": None,
            "source_types": ["confluence"],
        },
        "run": {"retriever": "dense", "top_k": 20},
        "retrieved_passages": [retrieval_record(candidate) for candidate in candidates],
        "retrieved_doc_ids": [candidate.passage.metadata["doc_id"] for candidate in candidates],
        "latency_ms": 12.5,
        "error": None,
    }


def _candidate(passage_id: str, doc_id: str, *, rank: int) -> RetrievalResult:
    return RetrievalResult(
        passage=Passage(
            id=passage_id,
            title=f"Title {passage_id}",
            text=f"Body {passage_id}",
            metadata={"doc_id": doc_id, "source_type": "confluence"},
        ),
        score=float(rank) / 100,
        rank=rank,
        metadata={"retriever": "chroma_dense", "score_kind": "chroma_distance"},
    )


def _write_dense_artifacts(path: Path, records: list[dict]) -> None:
    path.mkdir(parents=True)
    (path / "results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    (path / "summary.json").write_text(
        json.dumps(
            {
                "retriever": "dense",
                "question_count": len(records),
                "successful_question_count": len(records),
                "error_count": 0,
                "passage_count": 20,
                "top_k": 20,
                "embedding_model": FORMAL_EMBEDDING_MODEL,
                "embedding_dimensions": FORMAL_EMBEDDING_DIMENSIONS,
            }
        ),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    unittest.main()
