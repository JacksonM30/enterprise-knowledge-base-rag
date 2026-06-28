from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.retrieval.chroma_index import build_chroma_index
from enterprise_rag.retrieval.embedding_inputs import TITLE_CHUNK_TEXT_V1
from enterprise_rag.runners.build_formal_dense_index import (
    FORMAL_EMBEDDING_DIMENSIONS,
    FORMAL_EMBEDDING_MODEL,
)
from enterprise_rag.runners.run_enterprise_retrieval import run_enterprise_retrieval
from enterprise_rag.runners.run_formal_retriever_selection import (
    FORMAL_RECALL_KS,
    run_formal_retriever_selection,
)
from tests.test_chroma_retrieval import RecordingEmbeddings, _passages, _write_chunks


class FormalRetrieverSelectionTests(unittest.TestCase):
    def test_runner_reuses_chroma_and_writes_dense_hybrid_comparisons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path = root / "questions.jsonl"
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            bm25_dir = root / "bm25"
            dense_dir = root / "dense"
            hybrid_dir = root / "hybrid"
            _write_questions(questions_path)
            _write_chunks(chunks_path, _passages())

            build_chroma_index(
                chunks_path=chunks_path,
                index_dir=index_dir,
                embedding_model=RecordingEmbeddings(),
                embedding_model_name=FORMAL_EMBEDDING_MODEL,
                embedding_dimensions=FORMAL_EMBEDDING_DIMENSIONS,
                embedding_template=TITLE_CHUNK_TEXT_V1,
                top_k=20,
            )
            run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=bm25_dir,
                retriever_name="bm25",
                top_k=20,
                recall_ks=FORMAL_RECALL_KS,
                print_summary=False,
            )
            query_model = RecordingEmbeddings()

            summary = run_formal_retriever_selection(
                questions_path=questions_path,
                chunks_path=chunks_path,
                index_dir=index_dir,
                bm25_dir=bm25_dir,
                dense_dir=dense_dir,
                hybrid_dir=hybrid_dir,
                expected_question_count=1,
                expected_chunk_count=2,
                embedding_model=query_model,
            )

            self.assertEqual(query_model.document_inputs, [])
            self.assertEqual(query_model.query_inputs, ["rollback", "rollback"])
            self.assertEqual(summary["status"], "awaiting_joint_analysis")
            self.assertTrue((dense_dir / "results.jsonl").is_file())
            self.assertTrue((dense_dir / "comparison_vs_bm25.json").is_file())
            self.assertTrue((hybrid_dir / "comparison_vs_bm25.json").is_file())
            self.assertTrue((hybrid_dir / "comparison_vs_dense.json").is_file())
            hybrid_record = json.loads(
                (hybrid_dir / "results.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(
                hybrid_record["retrieved_passages"][0]["retrieval_metadata"][
                    "fusion"
                ],
                "weighted_rrf",
            )

    def test_preflight_refuses_existing_output_before_query_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path = root / "questions.jsonl"
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            bm25_dir = root / "bm25"
            dense_dir = root / "dense"
            _write_questions(questions_path)
            _write_chunks(chunks_path, _passages())
            build_chroma_index(
                chunks_path=chunks_path,
                index_dir=index_dir,
                embedding_model=RecordingEmbeddings(),
                embedding_model_name=FORMAL_EMBEDDING_MODEL,
                embedding_dimensions=FORMAL_EMBEDDING_DIMENSIONS,
            )
            run_enterprise_retrieval(
                questions_path=questions_path,
                chunks_path=chunks_path,
                output_dir=bm25_dir,
                retriever_name="bm25",
                top_k=20,
                recall_ks=FORMAL_RECALL_KS,
                print_summary=False,
            )
            dense_dir.mkdir()
            query_model = RecordingEmbeddings()

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                run_formal_retriever_selection(
                    questions_path=questions_path,
                    chunks_path=chunks_path,
                    index_dir=index_dir,
                    bm25_dir=bm25_dir,
                    dense_dir=dense_dir,
                    hybrid_dir=root / "hybrid",
                    expected_question_count=1,
                    expected_chunk_count=2,
                    embedding_model=query_model,
                )

            self.assertEqual(query_model.query_inputs, [])


def _write_questions(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "question_id": "q_1",
                "question": "rollback",
                "question_type": "basic",
                "source_types": ["confluence"],
                "expected_doc_ids": ["doc_1"],
            }
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
