from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding

from enterprise_rag.retrieval.base import passage_from_metadata, passage_to_metadata
from enterprise_rag.retrieval.bm25 import BM25Retriever
from enterprise_rag.retrieval.dense import DenseRetriever
from enterprise_rag.retrieval.passages import (
    load_chunk_passages,
    passage_from_chunk_record,
)


def _chunk_record() -> dict:
    return {
        "chunk_id": "doc_1::chunk_0002",
        "doc_id": "doc_1",
        "source_type": "confluence",
        "source_path": "data/raw/doc_1.txt",
        "title": "Rollback Procedure",
        "heading_path": [],
        "chunk_index": 2,
        "text": "Rollback the deployment by restoring the previous release.",
        "char_count": 59,
        "token_count": None,
        "content_hash": "abc123",
        "chunk_content_hash": "chunk123",
        "source_start_char": 100,
        "source_end_char": 159,
        "metadata": {
            "corpus_name": "fixture",
            "role": "gold",
        },
    }


class PassageAdapterTests(unittest.TestCase):
    def test_chunk_record_preserves_complete_metadata(self) -> None:
        passage = passage_from_chunk_record(_chunk_record())

        self.assertEqual(passage.id, "doc_1::chunk_0002")
        self.assertNotIn("chunk_id", passage.metadata)
        self.assertEqual(passage.title, "Rollback Procedure")
        self.assertEqual(passage.metadata["doc_id"], "doc_1")
        self.assertEqual(passage.metadata["source_path"], "data/raw/doc_1.txt")
        self.assertEqual(passage.metadata["chunk_index"], 2)
        self.assertEqual(passage.metadata["source_start_char"], 100)
        self.assertEqual(passage.metadata["content_hash"], "abc123")
        self.assertEqual(passage.metadata["chunk_content_hash"], "chunk123")

    def test_langchain_metadata_round_trip_is_lossless(self) -> None:
        passage = passage_from_chunk_record(_chunk_record())

        restored = passage_from_metadata(
            passage_to_metadata(passage),
            passage.text,
        )

        self.assertEqual(restored, passage)

    def test_load_chunk_passages_reads_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text(json.dumps(_chunk_record()) + "\n", encoding="utf-8")

            passages = load_chunk_passages(path)

        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0].metadata["doc_id"], "doc_1")

    def test_bm25_result_keeps_passage_metadata(self) -> None:
        relevant = passage_from_chunk_record(_chunk_record())
        distractor_record = _chunk_record() | {
            "chunk_id": "doc_2::chunk_0000",
            "doc_id": "doc_2",
            "text": "Cafeteria opening hours and lunch menu.",
        }
        distractor = passage_from_chunk_record(distractor_record)

        results = BM25Retriever([relevant, distractor], top_k=2).retrieve(
            "How do I rollback the deployment?"
        )
        result = next(item for item in results if item.passage.id == relevant.id)

        self.assertEqual(result.passage.metadata["doc_id"], "doc_1")
        self.assertEqual(result.passage.metadata["source_path"], "data/raw/doc_1.txt")

    def test_dense_result_keeps_passage_metadata(self) -> None:
        passage = passage_from_chunk_record(_chunk_record())
        result = DenseRetriever(
            [passage],
            embedding_model=DeterministicFakeEmbedding(size=8),
            top_k=1,
        ).retrieve("rollback deployment")[0]

        self.assertEqual(result.passage, passage)


if __name__ == "__main__":
    unittest.main()
