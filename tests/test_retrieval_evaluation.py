from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings

from enterprise_rag.evaluation.comparison import compare_retrieval_runs
from enterprise_rag.evaluation.migration import migrate_retrieval_run
from enterprise_rag.evaluation.retrieval import (
    aggregate_retrieval_records,
    document_retrieval_metrics,
)
from enterprise_rag.runners.run_enterprise_retrieval import (
    run_enterprise_retrieval,
)


class RetrievalEvaluationTests(unittest.TestCase):
    def test_document_metrics_use_ranked_chunks_without_doc_deduplication(self) -> None:
        metrics = document_retrieval_metrics(
            ["doc_a", "doc_a", "doc_gold", "doc_b"],
            ["doc_gold"],
        )

        self.assertFalse(metrics["document_hit_at_1"])
        self.assertEqual(metrics["document_recall_at_1"], 0.0)
        self.assertTrue(metrics["document_hit_at_3"])
        self.assertEqual(metrics["document_recall_at_3"], 1.0)
        self.assertTrue(metrics["all_expected_documents_hit_at_3"])
        self.assertEqual(metrics["first_relevant_rank"], 3)
        self.assertAlmostEqual(metrics["reciprocal_rank"], 1 / 3)

    def test_document_metrics_support_multiple_expected_documents(self) -> None:
        metrics = document_retrieval_metrics(
            ["doc_b", "doc_expected_2"],
            ["doc_expected_1", "doc_expected_2"],
        )

        self.assertEqual(metrics["first_relevant_rank"], 2)
        self.assertTrue(metrics["document_hit_at_3"])
        self.assertEqual(metrics["document_recall_at_3"], 0.5)
        self.assertFalse(metrics["all_expected_documents_hit_at_3"])

    def test_document_metrics_deduplicate_repeated_gold_document_chunks(self) -> None:
        metrics = document_retrieval_metrics(
            ["doc_expected_1", "doc_expected_1", "doc_other"],
            ["doc_expected_1", "doc_expected_2"],
        )

        self.assertEqual(metrics["document_recall_at_3"], 0.5)
        self.assertEqual(metrics["gold_chunk_hits_at_3"], 2)
        self.assertFalse(metrics["all_expected_documents_hit_at_3"])

    def test_cutoff_20_preserves_document_recall_and_gold_chunk_hits(self) -> None:
        retrieved_doc_ids = [
            "doc_gold",
            "doc_gold",
            *[f"doc_other_{index}" for index in range(18)],
        ]
        metrics = document_retrieval_metrics(
            retrieved_doc_ids,
            ["doc_gold"],
            recall_ks=(1, 20),
        )

        self.assertEqual(metrics["document_recall_at_20"], 1.0)
        self.assertEqual(metrics["gold_chunk_hits_at_20"], 2)

        record = {
            "question": {"id": "q1", "type": "basic"},
            "metrics": metrics,
            "latency_ms": 1.0,
            "error": None,
        }
        summary = aggregate_retrieval_records([record], recall_ks=(1, 20))

        self.assertEqual(summary["mean_document_recall_at_20"], 1.0)
        self.assertEqual(summary["mean_gold_chunk_hits_at_20"], 2.0)
        self.assertEqual(
            summary["question_type_breakdown"]["basic"][
                "mean_gold_chunk_hits_at_20"
            ],
            2.0,
        )

    def test_runner_rejects_top_k_below_custom_metric_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, chunks_path = _write_fixture_inputs(root)

            with self.assertRaisesRegex(ValueError, "top_k must be at least 20"):
                run_enterprise_retrieval(
                    questions_path=questions_path,
                    chunks_path=chunks_path,
                    output_dir=root / "output",
                    top_k=10,
                    recall_ks=(1, 20),
                    print_summary=False,
                )

    def test_aggregate_summary_includes_misses_and_question_types(self) -> None:
        records = [
            _record("q1", "basic", rank=1, latency_ms=10),
            _record("q2", "semantic", rank=None, latency_ms=20),
        ]

        summary = aggregate_retrieval_records(records)

        self.assertEqual(summary["document_hit_rate_at_1"], 0.5)
        self.assertEqual(summary["mean_document_recall_at_10"], 0.5)
        self.assertEqual(summary["all_expected_documents_hit_rate_at_10"], 0.5)
        self.assertEqual(summary["mrr"], 0.5)
        self.assertEqual(summary["missed_question_ids_at_10"], ["q2"])
        self.assertEqual(summary["incomplete_question_ids_at_10"], ["q2"])
        self.assertEqual(summary["query_latency_ms"]["p50"], 10)
        self.assertEqual(summary["query_latency_ms"]["p95"], 20)
        self.assertEqual(
            summary["question_type_breakdown"]["basic"]["document_hit_rate_at_1"],
            1.0,
        )

    def test_runner_writes_bm25_results_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path = root / "questions.jsonl"
            chunks_path = root / "chunks.jsonl"
            output_dir = root / "retrieval"
            questions_path.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "question_type": "basic",
                        "question": "signing credentials rotation procedure",
                        "expected_doc_ids": ["doc_gold"],
                        "gold_answer": "Use the rotation procedure.",
                        "source_types": ["confluence"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            chunk_rows = [
                _chunk(
                    "doc_gold",
                    0,
                    "Signing credentials rotation procedure and rollback steps.",
                )
            ] + [
                _chunk(
                    f"doc_{index}",
                    0,
                    f"Cafeteria menu item number {index}.",
                )
                for index in range(10)
            ]
            chunks_path.write_text(
                "".join(json.dumps(row) + "\n" for row in chunk_rows),
                encoding="utf-8",
            )

            results_path, summary_path = run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=output_dir,
                top_k=10,
                print_summary=False,
            )

            result = json.loads(results_path.read_text(encoding="utf-8"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(result["schema_version"], "enterprise_retrieval_v1")
            self.assertEqual(result["question"]["id"], "q1")
            self.assertTrue(result["metrics"]["document_hit_at_1"])
            self.assertEqual(result["metrics"]["document_recall_at_1"], 1.0)
            self.assertTrue(
                result["metrics"]["all_expected_documents_hit_at_1"]
            )
            self.assertEqual(result["retrieved_passages"][0]["score"], None)
            self.assertIsNotNone(result["retrieved_passages"][0]["doc_id"])
            self.assertIn("doc_id", result["retrieved_passages"][0]["metadata"])
            self.assertEqual(
                result["retrieved_unique_doc_ids"],
                list(dict.fromkeys(result["retrieved_doc_ids"])),
            )
            self.assertEqual(summary["question_count"], 1)
            self.assertEqual(summary["passage_count"], 11)
            self.assertEqual(summary["retriever"], "bm25")

    def test_runner_rejects_missing_expected_document(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path = root / "questions.jsonl"
            chunks_path = root / "chunks.jsonl"
            questions_path.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "question": "Question",
                        "expected_doc_ids": ["missing_doc"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            chunks_path.write_text(
                json.dumps(_chunk("doc_present", 0, "Text")) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "missing from the chunk corpus"):
                run_enterprise_retrieval(
                    questions_path=questions_path,
                    chunks_path=chunks_path,
                    output_dir=root / "output",
                    top_k=10,
                    print_summary=False,
                )

    def test_dense_runner_reuses_cached_document_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, chunks_path = _write_fixture_inputs(root)
            cache_dir = root / "cache"
            first_model = CountingEmbeddings(size=8)

            _, first_summary_path = run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=root / "dense-first",
                retriever_name="dense",
                top_k=10,
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
                embedding_cache_dir=cache_dir,
                embedding_model=first_model,
                print_summary=False,
            )

            first_summary = json.loads(first_summary_path.read_text(encoding="utf-8"))
            self.assertEqual(first_model.document_count, 11)
            self.assertFalse(first_summary["embedding_cache_hit"])
            self.assertEqual(first_summary["embedding_model"], "fake-v1")
            self.assertEqual(first_summary["embedding_dimensions"], 8)

            second_model = CountingEmbeddings(size=8)
            _, second_summary_path = run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=root / "dense-second",
                retriever_name="dense",
                top_k=10,
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
                embedding_cache_dir=cache_dir,
                embedding_model=second_model,
                print_summary=False,
            )

            second_summary = json.loads(second_summary_path.read_text(encoding="utf-8"))
            self.assertEqual(second_model.document_count, 0)
            self.assertEqual(second_model.query_count, 1)
            self.assertTrue(second_summary["embedding_cache_hit"])

    def test_hybrid_runner_reuses_cache_and_records_rrf_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, chunks_path = _write_fixture_inputs(root)
            cache_dir = root / "cache"
            seed_model = CountingEmbeddings(size=8)
            run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=root / "dense-seed",
                retriever_name="dense",
                top_k=10,
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
                embedding_cache_dir=cache_dir,
                embedding_model=seed_model,
                print_summary=False,
            )
            hybrid_model = CountingEmbeddings(size=8)

            results_path, summary_path = run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=root / "hybrid",
                retriever_name="hybrid",
                top_k=10,
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
                embedding_cache_dir=cache_dir,
                embedding_model=hybrid_model,
                hybrid_candidate_k=20,
                hybrid_weights=(0.5, 0.5),
                hybrid_rrf_k=60,
                require_embedding_cache_hit=True,
                print_summary=False,
            )

            result = json.loads(results_path.read_text(encoding="utf-8"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(hybrid_model.document_count, 0)
            self.assertEqual(hybrid_model.query_count, 1)
            self.assertTrue(summary["embedding_cache_hit"])
            self.assertEqual(summary["component_candidate_k"], 20)
            self.assertEqual(summary["weights"], [0.5, 0.5])
            self.assertEqual(summary["rrf_k"], 60)
            self.assertEqual(summary["component_retrievers"], ["bm25", "dense"])
            self.assertEqual(
                result["retrieved_passages"][0]["retrieval_metadata"]["fusion"],
                "langchain_ensemble_rrf",
            )
            self.assertIn(
                "doc_id",
                result["retrieved_passages"][0]["metadata"],
            )

    def test_hybrid_runner_refuses_missing_required_corpus_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, chunks_path = _write_fixture_inputs(root)
            model = CountingEmbeddings(size=8)

            with self.assertRaisesRegex(RuntimeError, "Refusing to embed corpus"):
                run_enterprise_retrieval(
                    questions_path=questions_path,
                    chunks_path=chunks_path,
                    output_dir=root / "hybrid",
                    retriever_name="hybrid",
                    top_k=10,
                    embedding_model_name="fake-v1",
                    embedding_dimensions=8,
                    embedding_cache_dir=root / "missing-cache",
                    embedding_model=model,
                    require_embedding_cache_hit=True,
                    print_summary=False,
                )

            self.assertEqual(model.document_count, 0)
            self.assertEqual(model.query_count, 0)

    def test_comparison_reports_fixed_and_regressed_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline_results = root / "baseline.jsonl"
            candidate_results = root / "candidate.jsonl"
            baseline_summary = root / "baseline_summary.json"
            candidate_summary = root / "candidate_summary.json"
            _write_result_rows(
                baseline_results,
                {"q_fixed": False, "q_regressed": True},
            )
            _write_result_rows(
                candidate_results,
                {"q_fixed": True, "q_regressed": False},
            )
            _write_summary(baseline_summary, retriever="bm25", recall=0.5, mrr=0.5)
            _write_summary(candidate_summary, retriever="dense", recall=0.5, mrr=0.6)

            comparison = compare_retrieval_runs(
                baseline_results_path=baseline_results,
                candidate_results_path=candidate_results,
                baseline_summary_path=baseline_summary,
                candidate_summary_path=candidate_summary,
                output_path=root / "comparison.json",
            )

            self.assertEqual(
                comparison["changes"]["at_10"]["document_hit"][
                    "fixed_question_ids"
                ],
                ["q_fixed"],
            )
            self.assertEqual(
                comparison["changes"]["at_10"]["document_hit"][
                    "regressed_question_ids"
                ],
                ["q_regressed"],
            )
            self.assertAlmostEqual(comparison["metric_deltas"]["mrr"], 0.1)

    def test_comparison_reports_fractional_recall_and_completion_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline_results = root / "baseline.jsonl"
            candidate_results = root / "candidate.jsonl"
            baseline_summary = root / "baseline_summary.json"
            candidate_summary = root / "candidate_summary.json"
            baseline_record = _comparison_record(
                "q_multi",
                retrieved_doc_ids=["doc_a"],
                expected_doc_ids=["doc_a", "doc_b"],
            )
            candidate_record = _comparison_record(
                "q_multi",
                retrieved_doc_ids=["doc_a", "doc_b"],
                expected_doc_ids=["doc_a", "doc_b"],
            )
            _write_records_and_summary(
                baseline_results,
                baseline_summary,
                record=baseline_record,
                retriever="baseline",
            )
            _write_records_and_summary(
                candidate_results,
                candidate_summary,
                record=candidate_record,
                retriever="candidate",
            )

            comparison = compare_retrieval_runs(
                baseline_results_path=baseline_results,
                candidate_results_path=candidate_results,
                baseline_summary_path=baseline_summary,
                candidate_summary_path=candidate_summary,
                output_path=root / "comparison.json",
            )

            self.assertEqual(
                comparison["changes"]["at_3"]["document_recall"][
                    "improved_question_ids"
                ],
                ["q_multi"],
            )
            self.assertEqual(
                comparison["changes"]["at_3"]["all_expected_documents_hit"][
                    "completed_question_ids"
                ],
                ["q_multi"],
            )
            self.assertEqual(
                comparison["metric_deltas"]["mean_document_recall_at_3"],
                0.5,
            )

    def test_comparison_reports_passage_and_document_ranking_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline_results = root / "baseline.jsonl"
            candidate_results = root / "candidate.jsonl"
            baseline_summary = root / "baseline_summary.json"
            candidate_summary = root / "candidate_summary.json"
            baseline_record = _comparison_record(
                "q_overlap",
                retrieved_doc_ids=["doc_a", "doc_b"],
                expected_doc_ids=["doc_a"],
                passage_ids=["passage_a", "passage_b"],
            )
            candidate_record = _comparison_record(
                "q_overlap",
                retrieved_doc_ids=["doc_a", "doc_c"],
                expected_doc_ids=["doc_a"],
                passage_ids=["passage_a", "passage_c"],
            )
            _write_records_and_summary(
                baseline_results,
                baseline_summary,
                record=baseline_record,
                retriever="baseline",
            )
            _write_records_and_summary(
                candidate_results,
                candidate_summary,
                record=candidate_record,
                retriever="candidate",
            )

            comparison = compare_retrieval_runs(
                baseline_results_path=baseline_results,
                candidate_results_path=candidate_results,
                baseline_summary_path=baseline_summary,
                candidate_summary_path=candidate_summary,
                output_path=root / "comparison.json",
            )

            overlap = comparison["ranking_overlap"]["at_3"]
            self.assertAlmostEqual(overlap["mean_passage_jaccard"], 1 / 3)
            self.assertAlmostEqual(overlap["mean_document_jaccard"], 1 / 3)
            details = overlap["per_question"]["q_overlap"]
            self.assertEqual(details["passage_overlap_count"], 1)
            self.assertEqual(
                details["candidate_only_doc_ids"],
                ["doc_c"],
            )

    def test_migration_recalculates_metrics_without_changing_rankings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "v0"
            output_dir = root / "v1"
            source_dir.mkdir()
            source_record = {
                "schema_version": "enterprise_retrieval_v0",
                "question": {
                    "id": "q_multi",
                    "type": "completeness",
                    "expected_doc_ids": ["doc_a", "doc_b"],
                },
                "run": {"retriever": "bm25", "top_k": 10},
                "retrieved_passages": [],
                "retrieved_doc_ids": ["doc_a", "doc_a", "doc_other"],
                "retrieved_unique_doc_ids": ["doc_a", "doc_other"],
                "metrics": {
                    "document_recall_at_1": True,
                    "document_recall_at_3": True,
                    "document_recall_at_5": True,
                    "document_recall_at_10": True,
                    "first_relevant_rank": 1,
                    "reciprocal_rank": 1.0,
                },
                "latency_ms": 12.5,
                "error": None,
            }
            (source_dir / "results.jsonl").write_text(
                json.dumps(source_record) + "\n",
                encoding="utf-8",
            )
            (source_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "schema_version": "enterprise_retrieval_v0",
                        "retriever": "bm25",
                        "top_k": 10,
                        "question_count": 1,
                        "successful_question_count": 1,
                        "error_count": 0,
                        "document_recall_at_1": 1.0,
                        "mrr": 1.0,
                        "query_latency_ms": {"mean": 12.5, "p50": 12.5, "p95": 12.5},
                        "question_type_breakdown": {},
                    }
                ),
                encoding="utf-8",
            )

            results_path, summary_path = migrate_retrieval_run(
                source_dir=source_dir,
                output_dir=output_dir,
            )

            migrated = json.loads(results_path.read_text(encoding="utf-8"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                migrated["retrieved_doc_ids"],
                source_record["retrieved_doc_ids"],
            )
            self.assertEqual(migrated["latency_ms"], 12.5)
            self.assertEqual(migrated["schema_version"], "enterprise_retrieval_v1")
            self.assertEqual(migrated["metrics"]["document_recall_at_3"], 0.5)
            self.assertFalse(
                migrated["metrics"]["all_expected_documents_hit_at_3"]
            )
            self.assertEqual(summary["mean_document_recall_at_3"], 0.5)
            self.assertEqual(summary["retriever"], "bm25")


def _record(
    question_id: str,
    question_type: str,
    *,
    rank: int | None,
    latency_ms: float,
) -> dict:
    metrics = document_retrieval_metrics(
        ["gold"] if rank == 1 else ["other"],
        ["gold"],
    )
    return {
        "question": {"id": question_id, "type": question_type},
        "metrics": metrics,
        "latency_ms": latency_ms,
        "error": None,
    }


def _chunk(doc_id: str, index: int, text: str) -> dict:
    return {
        "chunk_id": f"{doc_id}::chunk_{index:04d}",
        "doc_id": doc_id,
        "source_type": "confluence",
        "source_path": f"data/raw/{doc_id}.txt",
        "title": doc_id,
        "heading_path": [],
        "chunk_index": index,
        "text": text,
        "char_count": len(text),
        "token_count": None,
        "content_hash": f"hash-{doc_id}",
        "metadata": {"corpus_name": "fixture"},
    }


class CountingEmbeddings(Embeddings):
    def __init__(self, *, size: int) -> None:
        self.size = size
        self.document_count = 0
        self.query_count = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_count += len(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_count += 1
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        values = [0.0] * self.size
        for index, byte in enumerate(text.encode("utf-8")):
            values[index % self.size] += float(byte)
        magnitude = sum(value * value for value in values) ** 0.5 or 1.0
        return [value / magnitude for value in values]


def _write_fixture_inputs(root: Path) -> tuple[Path, Path]:
    questions_path = root / "questions.jsonl"
    chunks_path = root / "chunks.jsonl"
    questions_path.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "question_type": "basic",
                "question": "signing credentials rotation procedure",
                "expected_doc_ids": ["doc_gold"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = [_chunk("doc_gold", 0, "Signing credentials rotation procedure.")] + [
        _chunk(f"doc_{index}", 0, f"Cafeteria menu item {index}.")
        for index in range(10)
    ]
    chunks_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return questions_path, chunks_path


def _write_result_rows(path: Path, hits: dict[str, bool]) -> None:
    rows = []
    for question_id, hit in hits.items():
        metrics = {}
        for k in (1, 3, 5, 10):
            metrics[f"document_hit_at_{k}"] = hit
            metrics[f"document_recall_at_{k}"] = 1.0 if hit else 0.0
            metrics[f"all_expected_documents_hit_at_{k}"] = hit
        metrics["first_relevant_rank"] = 1 if hit else None
        metrics["reciprocal_rank"] = 1.0 if hit else 0.0
        rows.append(
            {
                "question": {"id": question_id},
                "metrics": metrics,
                "error": None,
            }
        )
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_summary(
    path: Path,
    *,
    retriever: str,
    recall: float,
    mrr: float,
) -> None:
    summary = {
        "retriever": retriever,
        "mrr": mrr,
    }
    for k in (1, 3, 5, 10):
        summary[f"document_hit_rate_at_{k}"] = recall
        summary[f"mean_document_recall_at_{k}"] = recall
        summary[f"all_expected_documents_hit_rate_at_{k}"] = recall
    path.write_text(json.dumps(summary), encoding="utf-8")


def _comparison_record(
    question_id: str,
    *,
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    passage_ids: list[str] | None = None,
) -> dict:
    return {
        "question": {"id": question_id, "type": "completeness"},
        "retrieved_passages": [
            {"passage_id": passage_id}
            for passage_id in passage_ids or []
        ],
        "retrieved_doc_ids": retrieved_doc_ids,
        "metrics": document_retrieval_metrics(
            retrieved_doc_ids,
            expected_doc_ids,
        ),
        "latency_ms": 1.0,
        "error": None,
    }


def _write_records_and_summary(
    results_path: Path,
    summary_path: Path,
    *,
    record: dict,
    retriever: str,
) -> None:
    results_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    summary = aggregate_retrieval_records([record])
    summary["retriever"] = retriever
    summary_path.write_text(json.dumps(summary), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
