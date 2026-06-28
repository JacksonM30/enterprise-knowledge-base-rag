from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from enterprise_rag.generation.prompts import UNSUPPORTED_ANSWER
from enterprise_rag.runners.run_formal_generation import (
    QWEN36_PLUS_MODEL_PROFILE,
    run_formal_generation,
)


class FakeResponse:
    def __init__(
        self,
        content: str,
        *,
        usage_metadata: dict[str, int] | None = None,
        request_id: str | None = None,
    ) -> None:
        self.content = content
        self.usage_metadata = usage_metadata
        self.response_metadata = {"request_id": request_id} if request_id else {}
        self.id = None


class QueueChatModel:
    def __init__(self, outputs: list[str | Exception]) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []

    def invoke(self, messages: list[dict[str, str]]) -> FakeResponse:
        self.calls.append(messages)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return FakeResponse(
            output,
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
            request_id=f"request-{len(self.calls)}",
        )


class FormalGenerationTest(unittest.TestCase):
    def test_successful_run_writes_trace_summary_and_official_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reranking_dir = root / "reranking"
            records = [_source_record("q_1"), _source_record("q_2")]
            _write_reranking_artifacts(reranking_dir, records)
            model = QueueChatModel(
                [
                    '{"answer":"Answer one.",'
                    '"cited_chunk_ids":["q_1::chunk_0001","q_1::chunk_0002"]}',
                    f'{{"answer":{json.dumps(UNSUPPORTED_ANSWER)},'
                    '"cited_chunk_ids":[]}',
                ]
            )

            result = run_formal_generation(
                mode="full",
                reranking_dir=reranking_dir,
                output_dir=root / "generation",
                model=model,
                model_profile=QWEN36_PLUS_MODEL_PROFILE,
                expected_source_question_count=2,
            )

            self.assertEqual(result["successful_question_count"], 2)
            self.assertEqual(result["unsupported_count"], 1)
            generated = _read_jsonl(root / "generation" / "results.jsonl")
            self.assertEqual(len(generated), 2)
            self.assertEqual(
                generated[0]["run"]["model_profile"],
                QWEN36_PLUS_MODEL_PROFILE,
            )
            self.assertEqual(generated[0]["run"]["model"], "qwen3.6-plus")
            self.assertNotIn("gold_answer", generated[0]["question"])
            self.assertNotIn("expected_doc_ids", generated[0]["question"])
            self.assertEqual(
                generated[0]["context"]["chunk_ids"],
                [f"q_1::chunk_{rank:04d}" for rank in range(1, 6)],
            )
            self.assertEqual(
                generated[0]["generation"]["cited_document_ids"],
                ["q_1::doc_1", "q_1::doc_2"],
            )
            self.assertEqual(generated[0]["generation"]["request_id"], "request-1")
            official = _read_jsonl(root / "generation" / "official_answers.jsonl")
            self.assertEqual(
                official[0],
                {
                    "question_id": "q_1",
                    "answer": "Answer one.",
                    "document_ids": ["q_1::doc_1", "q_1::doc_2"],
                },
            )
            self.assertEqual(official[1]["document_ids"], [])
            summary = _read_json(root / "generation" / "summary.json")
            self.assertEqual(summary["token_usage"]["total_tokens"], 240)
            self.assertEqual(summary["citation_count"]["total"], 2)

    def test_provider_parse_and_citation_errors_continue_without_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reranking_dir = root / "reranking"
            records = [
                _source_record("q_provider"),
                _source_record("q_parse"),
                _source_record("q_citation"),
                _source_record("q_success"),
            ]
            _write_reranking_artifacts(reranking_dir, records)
            model = QueueChatModel(
                [
                    RuntimeError("provider unavailable"),
                    "not json",
                    '{"answer":"Wrong citation.",'
                    '"cited_chunk_ids":["outside"]}',
                    '{"answer":"Recovered.",'
                    '"cited_chunk_ids":["q_success::chunk_0001"]}',
                ]
            )

            result = run_formal_generation(
                mode="full",
                reranking_dir=reranking_dir,
                output_dir=root / "generation",
                model=model,
                expected_source_question_count=4,
            )

            self.assertEqual(len(model.calls), 4)
            self.assertEqual(result["successful_question_count"], 1)
            self.assertEqual(result["error_count"], 3)
            self.assertFalse((root / "generation" / "official_answers.jsonl").exists())
            generated = _read_jsonl(root / "generation" / "results.jsonl")
            self.assertIsNotNone(generated[0]["errors"]["provider"])
            self.assertIsNotNone(generated[1]["errors"]["parse"])
            self.assertIsNotNone(generated[2]["errors"]["citation_validation"])
            self.assertIsNone(generated[3]["errors"]["provider"])

    def test_smoke_selection_preserves_requested_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reranking_dir = root / "reranking"
            records = [_source_record("q_1"), _source_record("q_2")]
            _write_reranking_artifacts(reranking_dir, records)
            model = QueueChatModel(
                [
                    '{"answer":"Two.","cited_chunk_ids":["q_2::chunk_0001"]}',
                    '{"answer":"One.","cited_chunk_ids":["q_1::chunk_0001"]}',
                ]
            )

            run_formal_generation(
                mode="smoke",
                reranking_dir=reranking_dir,
                output_dir=root / "generation",
                model=model,
                expected_source_question_count=2,
                smoke_question_ids=("q_2", "q_1"),
            )

            generated = _read_jsonl(root / "generation" / "results.jsonl")
            self.assertEqual(
                [record["question"]["id"] for record in generated],
                ["q_2", "q_1"],
            )

    def test_preflight_rejects_existing_output_before_model_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reranking_dir = root / "reranking"
            _write_reranking_artifacts(reranking_dir, [_source_record("q_1")])
            output_dir = root / "generation"
            output_dir.mkdir()
            model = QueueChatModel([])

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                run_formal_generation(
                    mode="full",
                    reranking_dir=reranking_dir,
                    output_dir=output_dir,
                    model=model,
                    expected_source_question_count=1,
                )

            self.assertEqual(model.calls, [])

    def test_preflight_rejects_bad_context_and_duplicate_question_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_context_dir = root / "bad_context"
            record = _source_record("q_1")
            record["trace"]["reranked_results"] = record["trace"][
                "reranked_results"
            ][:4]
            _write_reranking_artifacts(bad_context_dir, [record])
            model = QueueChatModel([])

            with self.assertRaisesRegex(ValueError, "five final chunks"):
                run_formal_generation(
                    mode="full",
                    reranking_dir=bad_context_dir,
                    output_dir=root / "output_1",
                    model=model,
                    expected_source_question_count=1,
                )

            duplicate_dir = root / "duplicate"
            _write_reranking_artifacts(
                duplicate_dir,
                [_source_record("q_1"), _source_record("q_1")],
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                run_formal_generation(
                    mode="full",
                    reranking_dir=duplicate_dir,
                    output_dir=root / "output_2",
                    model=model,
                    expected_source_question_count=2,
                )
            self.assertEqual(model.calls, [])


def _source_record(question_id: str) -> dict[str, Any]:
    chunks = [_chunk(question_id, rank) for rank in range(1, 6)]
    return {
        "schema_version": "enterprise_reranking_v1",
        "question": {
            "id": question_id,
            "text": f"Question {question_id}?",
            "type": "basic",
            "source_types": ["confluence"],
            "expected_doc_ids": [f"{question_id}::doc_1"],
            "gold_answer": "Hidden answer",
        },
        "run": {
            "mode": "full",
            "candidate_retriever": "dense",
            "candidate_k": 20,
            "top_k": 5,
            "reranker_provider": "dashscope",
            "reranker_model": "qwen3-rerank",
        },
        "trace": {
            "query": f"Question {question_id}?",
            "candidate_k": 20,
            "top_k": 5,
            "reranked_results": chunks,
            "reranker": {
                "provider": "dashscope",
                "model": "qwen3-rerank",
                "status": "success",
                "result_count": 5,
            },
        },
        "metrics": {},
        "error": None,
    }


def _chunk(question_id: str, rank: int) -> dict[str, Any]:
    doc_number = 1 if rank in {1, 3} else rank
    doc_id = f"{question_id}::doc_{doc_number}"
    return {
        "rank": rank,
        "score": 1.0 - rank / 10,
        "passage_id": f"{question_id}::chunk_{rank:04d}",
        "doc_id": doc_id,
        "title": f"Title {rank}",
        "text": f"Evidence text {rank}",
        "metadata": {"doc_id": doc_id, "source_type": "confluence"},
        "retrieval_metadata": {
            "retriever": "chroma_dense",
            "reranker": "dashscope",
        },
    }


def _write_reranking_artifacts(path: Path, records: list[dict[str, Any]]) -> None:
    path.mkdir(parents=True)
    (path / "results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    question_ids = [record["question"]["id"] for record in records]
    (path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "enterprise_reranking_v1",
                "mode": "full",
                "candidate_retriever": "dense",
                "candidate_k": 20,
                "top_k": 5,
                "reranker_provider": "dashscope",
                "reranker_model": "qwen3-rerank",
                "question_count": len(records),
                "successful_question_count": len(records),
                "error_count": 0,
                "selected_question_ids": question_ids,
            }
        ),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
