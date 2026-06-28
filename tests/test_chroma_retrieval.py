from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from enterprise_rag.retrieval.chroma import (
    DEFAULT_CHROMA_TOP_K,
    ChromaDenseRetriever,
)
from enterprise_rag.retrieval.chunk_store import ChunkStore
from enterprise_rag.retrieval.types import Passage


class RecordingEmbeddings(Embeddings):
    def __init__(self, *, size: int = 8) -> None:
        self.size = size
        self.document_inputs: list[str] = []
        self.query_inputs: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_inputs.extend(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_inputs.append(text)
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        values = [0.0] * self.size
        for index, byte in enumerate(text.encode("utf-8")):
            values[index % self.size] += float(byte)
        magnitude = sum(value * value for value in values) ** 0.5 or 1.0
        return [value / magnitude for value in values]


class BatchRecordingEmbeddings(RecordingEmbeddings):
    def __init__(self, *, size: int = 8) -> None:
        super().__init__(size=size)
        self.document_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return super().embed_documents(texts)


class ChunkStoreTests(unittest.TestCase):
    def test_get_many_preserves_requested_order(self) -> None:
        first, second = _passages()
        store = ChunkStore([first, second])

        self.assertEqual(store.get_many([second.id, first.id]), [second, first])
        self.assertEqual(len(store), 2)

    def test_duplicate_chunk_id_is_rejected(self) -> None:
        first, _ = _passages()

        with self.assertRaisesRegex(ValueError, "Duplicate chunk ID"):
            ChunkStore([first, first])

    def test_missing_chunk_id_is_rejected(self) -> None:
        store = ChunkStore([_passages()[0]])

        with self.assertRaisesRegex(KeyError, "does not contain"):
            store.get("missing")

    def test_from_jsonl_rejects_malformed_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text('{"doc_id": "missing_chunk_id"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "invalid chunk record"):
                ChunkStore.from_jsonl(path)

    def test_from_jsonl_loads_original_passages(self) -> None:
        passages = _passages()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            _write_chunks(path, passages)

            store = ChunkStore.from_jsonl(path)

        self.assertEqual(
            [passage.id for passage in store.passages()],
            [passage.id for passage in passages],
        )
        self.assertEqual(store.get(passages[0].id).text, passages[0].text)


class ChromaDenseRetrieverTests(unittest.TestCase):
    def test_default_top_k_matches_formal_candidate_pool(self) -> None:
        self.assertEqual(DEFAULT_CHROMA_TOP_K, 20)

    def test_build_reload_and_hydrate_original_passages(self) -> None:
        first, second = _passages()
        store = ChunkStore([first, second])
        query = "rollback deployment"

        with tempfile.TemporaryDirectory() as tmp:
            persist_directory = Path(tmp) / "chroma"
            build_model = RecordingEmbeddings()
            ChromaDenseRetriever.build(
                chunk_store=store,
                embedding_model=build_model,
                persist_directory=persist_directory,
                collection_name="test_collection",
                top_k=2,
            )

            self.assertEqual(
                build_model.document_inputs,
                [
                    "Rollback Procedure\n\nRestore the previous release.",
                    "Cafeteria Guide\n\nLunch is served at noon.",
                ],
            )

            reloaded_model = RecordingEmbeddings()
            retriever = ChromaDenseRetriever.load(
                chunk_store=store,
                embedding_model=reloaded_model,
                persist_directory=persist_directory,
                collection_name="test_collection",
                top_k=2,
            )
            results = retriever.retrieve(query)

            self.assertEqual(reloaded_model.document_inputs, [])
            self.assertEqual(reloaded_model.query_inputs, [query])
            self.assertEqual(
                {result.passage.id for result in results},
                {first.id, second.id},
            )
            self.assertEqual(
                {result.passage.id: result.passage for result in results},
                {first.id: first, second.id: second},
            )
            self.assertEqual([result.rank for result in results], [1, 2])
            self.assertTrue(all(result.score is not None for result in results))
            self.assertTrue(
                all(
                    result.metadata["score_kind"] == "chroma_distance"
                    for result in results
                )
            )

    def test_build_inserts_passages_in_bounded_batches(self) -> None:
        passages = _passages()
        store = ChunkStore(passages)

        with tempfile.TemporaryDirectory() as tmp:
            model = BatchRecordingEmbeddings()
            retriever = ChromaDenseRetriever.build(
                chunk_store=store,
                embedding_model=model,
                persist_directory=Path(tmp) / "chroma",
                collection_name="batch_collection",
                insert_batch_size=1,
            )

            self.assertEqual(
                model.document_batches,
                [
                    ["Rollback Procedure\n\nRestore the previous release."],
                    ["Cafeteria Guide\n\nLunch is served at noon."],
                ],
            )
            self.assertEqual(retriever.count(), len(passages))

    def test_chroma_metadata_contains_only_filter_fields(self) -> None:
        first, second = _passages()
        store = ChunkStore([first, second])

        with tempfile.TemporaryDirectory() as tmp:
            persist_directory = Path(tmp) / "chroma"
            model = RecordingEmbeddings()
            ChromaDenseRetriever.build(
                chunk_store=store,
                embedding_model=model,
                persist_directory=persist_directory,
                collection_name="metadata_collection",
            )
            vectorstore = Chroma(
                collection_name="metadata_collection",
                embedding_function=model,
                persist_directory=str(persist_directory),
                create_collection_if_not_exists=False,
            )
            records = vectorstore.get(include=["metadatas"])

        metadata_by_id = dict(zip(records["ids"], records["metadatas"], strict=True))
        self.assertEqual(
            metadata_by_id,
            {
                first.id: {"doc_id": "doc_1", "source_type": "confluence"},
                second.id: {"doc_id": "doc_2", "source_type": "confluence"},
            },
        )

    def test_unknown_chroma_result_id_fails_without_document_fallback(self) -> None:
        indexed_passage = _passages()[0]
        mismatched_store = ChunkStore([_passages()[1]])

        with tempfile.TemporaryDirectory() as tmp:
            persist_directory = Path(tmp) / "chroma"
            model = RecordingEmbeddings()
            ChromaDenseRetriever.build(
                chunk_store=ChunkStore([indexed_passage]),
                embedding_model=model,
                persist_directory=persist_directory,
                collection_name="mismatch_collection",
            )
            retriever = ChromaDenseRetriever.load(
                chunk_store=mismatched_store,
                embedding_model=RecordingEmbeddings(),
                persist_directory=persist_directory,
                collection_name="mismatch_collection",
            )

            with self.assertRaisesRegex(KeyError, "does not contain"):
                retriever.retrieve("rollback")


def _passages() -> tuple[Passage, Passage]:
    return (
        Passage(
            id="doc_1::chunk_0000",
            text="Restore the previous release.",
            title="Rollback Procedure",
            metadata={
                "doc_id": "doc_1",
                "source_type": "confluence",
                "heading_path": ["Operations"],
            },
        ),
        Passage(
            id="doc_2::chunk_0000",
            text="Lunch is served at noon.",
            title="Cafeteria Guide",
            metadata={
                "doc_id": "doc_2",
                "source_type": "confluence",
                "heading_path": ["Facilities"],
            },
        ),
    )


def _write_chunks(path: Path, passages: tuple[Passage, ...]) -> None:
    rows = [
        {
            "chunk_id": passage.id,
            "doc_id": passage.metadata["doc_id"],
            "source_type": passage.metadata["source_type"],
            "source_path": f"data/raw/{passage.metadata['doc_id']}.txt",
            "title": passage.title,
            "heading_path": passage.metadata["heading_path"],
            "chunk_index": 0,
            "text": passage.text,
            "char_count": len(passage.text),
            "token_count": None,
            "content_hash": "content-hash",
            "chunk_content_hash": "chunk-hash",
            "source_start_char": 0,
            "source_end_char": len(passage.text),
            "metadata": {},
        }
        for passage in passages
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
