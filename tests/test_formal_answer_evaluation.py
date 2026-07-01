from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from enterprise_rag.evaluation.enterprise_rag_bench import (
    LocalDocument,
    evaluate_answer_rows,
)
from enterprise_rag.evaluation.glm_judge import GLM52Judge
from enterprise_rag.runners.run_formal_answer_evaluation import (
    prepare_evaluation_input,
    run_formal_answer_evaluation,
)


class KeyedJudge:
    def __init__(self, outputs: dict[tuple[str, str], list[str]]) -> None:
        self.outputs = {key: list(values) for key, values in outputs.items()}
        self.calls: list[tuple[str, str, int]] = []
        self._lock = threading.Lock()

    def complete(
        self,
        prompt: str,
        *,
        stage: str,
        question_id: str,
        attempt: int,
    ) -> str:
        del prompt
        with self._lock:
            self.calls.append((question_id, stage, attempt))
            return self.outputs[(question_id, stage)].pop(0)


class FormalAnswerEvaluationTest(unittest.TestCase):
    def test_glm_stream_discards_reasoning_content(self) -> None:
        chunks = [
            SimpleNamespace(
                id="req-1",
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            reasoning_content="private reasoning",
                        )
                    )
                ],
            ),
            SimpleNamespace(
                id="req-1",
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content='{"aligned":', reasoning_content=None)
                    )
                ],
            ),
            SimpleNamespace(
                id="req-1",
                usage={"total_tokens": 12},
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content='"yes"}', reasoning_content=None)
                    )
                ],
            ),
        ]
        completions = SimpleNamespace(create=lambda **_: iter(chunks))
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        judge = GLM52Judge(client=client)

        response = judge.complete(
            "prompt", stage="correctness", question_id="q1", attempt=1
        )

        self.assertEqual(response, '{"aligned":"yes"}')
        self.assertNotIn("private reasoning", json.dumps(judge.traces))
        self.assertEqual(judge.traces[0]["request_id"], "req-1")

    def test_prepare_input_preserves_failure_and_derives_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_1 = root / "doc_1.txt"
            source_2 = root / "doc_2.txt"
            source_1.write_text("Title 1\n\nBody 1", encoding="utf-8")
            source_2.write_text("Title 2\n\nBody 2", encoding="utf-8")
            questions = [
                _question("q1", "doc_1"),
                _question("qst_0190", "doc_2"),
            ]
            generation = [
                _generation_record("q1", "doc_1", successful=True),
                _generation_record("qst_0190", "doc_2", successful=False),
            ]
            corpus = [
                _manifest_row("doc_1", "Title 1", source_1),
                _manifest_row("doc_2", "Title 2", source_2),
            ]
            questions_path = root / "questions.jsonl"
            generation_path = root / "generation.jsonl"
            corpus_path = root / "manifest.jsonl"
            _write_jsonl(questions_path, questions)
            _write_jsonl(generation_path, generation)
            _write_jsonl(corpus_path, corpus)

            result = prepare_evaluation_input(
                generation_results_path=generation_path,
                questions_path=questions_path,
                corpus_manifest_path=corpus_path,
                output_dir=root / "evaluation",
                expected_question_count=2,
            )

            answers = _read_jsonl(root / "evaluation" / "answers.jsonl")
            self.assertEqual(result["question_count"], 2)
            self.assertEqual(answers[0]["document_ids"], ["doc_1"])
            self.assertTrue(answers[1]["force_zero"])
            self.assertEqual(answers[1]["document_ids"], [])

    def test_document_correction_preserves_original_and_corrected_gold(self) -> None:
        qid = "q1"
        gold = "gold_doc"
        candidate = "candidate_doc"
        classification = json.dumps(
            {
                gold: {"reason": "wrong date", "classification": "invalid"},
                candidate: {"reason": "matches query", "classification": "valid"},
            }
        )
        judge = KeyedJudge(
            {
                (qid, "document_consensus_1"): [classification],
                (qid, "document_consensus_2"): [classification],
                (qid, "document_consensus_3"): [classification],
                (qid, "gold_answer_update"): ["Corrected gold answer"],
                (qid, "anti_hallucination_fact_extraction"): ["[]"],
                (qid, "fact_extraction"): ['["Corrected fact"]'],
                (qid, "fact_validation_0"): ["yes"],
                (qid, "answer_correctness"): [
                    '{"reason":"aligned","aligned":"yes"}'
                ],
            }
        )
        question = _question(qid, gold)
        answer = {
            "question_id": qid,
            "answer": "Corrected answer",
            "document_ids": [candidate],
        }
        documents = {
            gold: LocalDocument(gold, "Gold", "Old content", "gold.txt"),
            candidate: LocalDocument(
                candidate, "Candidate", "Correct content", "candidate.txt"
            ),
        }

        result = evaluate_answer_rows(
            answers=[answer],
            questions=[question],
            documents=documents,
            judge=judge,
        )["questions"][0]

        self.assertTrue(result["corrected"])
        self.assertEqual(result["original_expected_doc_ids"], [gold])
        self.assertEqual(result["corrected_expected_doc_ids"], [candidate])
        self.assertEqual(result["original_gold_answer"], "Gold answer")
        self.assertEqual(result["corrected_gold_answer"], "Corrected gold answer")
        self.assertEqual(result["original_document_recall_pct"], 0.0)
        self.assertEqual(result["document_recall_pct"], 100.0)

    def test_forced_failure_scores_zero_without_judge_call(self) -> None:
        judge = KeyedJudge({})
        question = _question("qst_0190", "gold_doc")
        answer = {
            "question_id": "qst_0190",
            "answer": "bare refusal",
            "document_ids": [],
            "pipeline_failure": "generation_format_failure",
            "force_zero": True,
        }

        output = evaluate_answer_rows(
            answers=[answer],
            questions=[question],
            documents={},
            judge=judge,
            force_zero_question_ids={"qst_0190"},
        )

        result = output["questions"][0]
        self.assertFalse(result["answer_correct"])
        self.assertEqual(result["completeness_pct"], 0.0)
        self.assertEqual(result["document_recall_pct"], 0.0)
        self.assertEqual(output["aggregate_stats"]["completed_questions"], 1)
        self.assertEqual(judge.calls, [])

    def test_stage_directory_is_reserved_before_judge_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_1 = root / "doc_1.txt"
            source_2 = root / "doc_2.txt"
            source_1.write_text("Title 1\n\nBody 1", encoding="utf-8")
            source_2.write_text("Title 2\n\nBody 2", encoding="utf-8")
            questions_path = root / "questions.jsonl"
            generation_path = root / "generation.jsonl"
            corpus_path = root / "manifest.jsonl"
            _write_jsonl(
                questions_path,
                [_question("q1", "doc_1"), _question("qst_0190", "doc_2")],
            )
            _write_jsonl(
                generation_path,
                [
                    _generation_record("q1", "doc_1", successful=True),
                    _generation_record("qst_0190", "doc_2", successful=False),
                ],
            )
            _write_jsonl(
                corpus_path,
                [
                    _manifest_row("doc_1", "Title 1", source_1),
                    _manifest_row("doc_2", "Title 2", source_2),
                ],
            )
            input_dir = root / "evaluation"
            prepare_evaluation_input(
                generation_results_path=generation_path,
                questions_path=questions_path,
                corpus_manifest_path=corpus_path,
                output_dir=input_dir,
                expected_question_count=2,
            )
            judge = ReservationCheckingJudge(
                stage_dir=input_dir / "smoke",
                outputs={
                    ("q1", "fact_validation_0"): ["yes"],
                    ("q1", "answer_correctness"): [
                        '{"reason":"aligned","aligned":"yes"}'
                    ],
                },
            )

            result = run_formal_answer_evaluation(
                mode="smoke",
                input_dir=input_dir,
                judge=judge,
                smoke_question_ids=("q1", "qst_0190"),
                expected_question_count=2,
            )

            self.assertEqual(result["question_count"], 2)
            self.assertTrue(judge.reservation_checks)
            self.assertTrue(all(judge.reservation_checks))


class ReservationCheckingJudge(KeyedJudge):
    def __init__(
        self,
        *,
        stage_dir: Path,
        outputs: dict[tuple[str, str], list[str]],
    ) -> None:
        super().__init__(outputs)
        self.stage_dir = stage_dir
        self.reservation_checks: list[bool] = []

    def complete(
        self,
        prompt: str,
        *,
        stage: str,
        question_id: str,
        attempt: int,
    ) -> str:
        self.reservation_checks.append(self.stage_dir.is_dir())
        return super().complete(
            prompt,
            stage=stage,
            question_id=question_id,
            attempt=attempt,
        )


def _question(question_id: str, doc_id: str) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "question_type": "basic",
        "source_types": ["confluence"],
        "question": f"Question {question_id}?",
        "expected_doc_ids": [doc_id],
        "gold_answer": "Gold answer",
        "answer_facts": ["Gold fact"],
    }


def _generation_record(
    question_id: str, doc_id: str, *, successful: bool
) -> dict[str, Any]:
    chunk_id = f"{doc_id}::chunk_0001"
    if successful:
        generation = {
            "raw_output": "valid json",
            "answer": "Generated answer",
            "cited_chunk_ids": [chunk_id],
            "cited_document_ids": [doc_id],
        }
        errors = {"provider": None, "parse": None, "citation_validation": None}
    else:
        generation = {
            "raw_output": "The provided context does not contain enough information.",
            "answer": None,
            "cited_chunk_ids": [],
            "cited_document_ids": [],
        }
        errors = {
            "provider": None,
            "parse": {"type": "GenerationParseError", "message": "not JSON"},
            "citation_validation": None,
        }
    return {
        "question": {"id": question_id},
        "context": {
            "chunks": [
                {"passage_id": chunk_id, "doc_id": doc_id},
            ]
        },
        "generation": generation,
        "errors": errors,
    }


def _manifest_row(doc_id: str, title: str, source_path: Path) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": title,
        "source_type": "confluence",
        "source_path": str(source_path),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    unittest.main()
