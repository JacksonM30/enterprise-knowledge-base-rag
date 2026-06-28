from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from enterprise_rag.retrieval.chroma_index import CHROMA_MANIFEST_FILENAME
from enterprise_rag.runners.build_formal_dense_index import (
    FORMAL_EMBEDDING_BATCH_SIZE,
    FORMAL_EMBEDDING_DIMENSIONS,
    FORMAL_EMBEDDING_MAX_RETRIES,
    FORMAL_EMBEDDING_MODEL,
    FORMAL_EMBEDDING_TIMEOUT_SECONDS,
    build_formal_dense_index,
)
from tests.test_chroma_index import FailingEmbeddings
from tests.test_chroma_retrieval import RecordingEmbeddings, _passages, _write_chunks


class FormalDenseIndexRunnerTests(unittest.TestCase):
    def test_build_configures_client_reloads_and_runs_smoke_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            questions_path = root / "questions.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            _write_questions(questions_path, count=3)
            model = RecordingEmbeddings()

            with patch(
                "enterprise_rag.runners.build_formal_dense_index.get_embedding_model",
                return_value=model,
            ) as get_model:
                summary = build_formal_dense_index(
                    chunks_path=chunks_path,
                    questions_path=questions_path,
                    index_dir=index_dir,
                    expected_chunk_count=2,
                )

            get_model.assert_called_once_with(
                provider="dashscope",
                model=FORMAL_EMBEDDING_MODEL,
                dimensions=FORMAL_EMBEDDING_DIMENSIONS,
                chunk_size=FORMAL_EMBEDDING_BATCH_SIZE,
                max_retries=FORMAL_EMBEDDING_MAX_RETRIES,
                timeout=FORMAL_EMBEDDING_TIMEOUT_SECONDS,
            )
            self.assertEqual(len(model.document_inputs), 2)
            self.assertEqual(model.query_inputs, ["question 0", "question 1", "question 2"])
            self.assertEqual(summary["chunk_count"], 2)
            self.assertEqual(len(summary["smoke_results"]), 3)
            self.assertTrue(
                all(row["result_count"] == 2 for row in summary["smoke_results"])
            )
            self.assertTrue((index_dir / CHROMA_MANIFEST_FILENAME).is_file())

    def test_preflight_rejects_wrong_chunk_count_before_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            questions_path = root / "questions.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            _write_questions(questions_path, count=3)
            model = RecordingEmbeddings()

            with self.assertRaisesRegex(ValueError, "chunk count mismatch"):
                build_formal_dense_index(
                    chunks_path=chunks_path,
                    questions_path=questions_path,
                    index_dir=index_dir,
                    expected_chunk_count=3,
                    embedding_model=model,
                )

            self.assertEqual(model.document_inputs, [])
            self.assertFalse(index_dir.exists())

    def test_preflight_rejects_existing_index_before_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            questions_path = root / "questions.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            _write_questions(questions_path, count=3)
            index_dir.mkdir()
            model = RecordingEmbeddings()

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                build_formal_dense_index(
                    chunks_path=chunks_path,
                    questions_path=questions_path,
                    index_dir=index_dir,
                    expected_chunk_count=2,
                    embedding_model=model,
                )

            self.assertEqual(model.document_inputs, [])

    def test_embedding_failure_leaves_no_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            questions_path = root / "questions.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            _write_questions(questions_path, count=3)

            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                build_formal_dense_index(
                    chunks_path=chunks_path,
                    questions_path=questions_path,
                    index_dir=index_dir,
                    expected_chunk_count=2,
                    embedding_model=FailingEmbeddings(),
                )

            self.assertFalse((index_dir / CHROMA_MANIFEST_FILENAME).exists())


def _write_questions(path: Path, *, count: int) -> None:
    rows = [
        {
            "question_id": f"q_{index}",
            "question": f"question {index}",
            "question_type": "basic",
            "source_types": ["confluence"],
            "expected_doc_ids": ["doc_1"],
        }
        for index in range(count)
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
