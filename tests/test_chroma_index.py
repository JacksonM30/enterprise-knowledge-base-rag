from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.retrieval.chroma import DEFAULT_CHROMA_COLLECTION
from enterprise_rag.retrieval.chroma_index import (
    CHROMA_DIRECTORY_NAME,
    CHROMA_INDEX_SCHEMA_VERSION,
    CHROMA_MANIFEST_FILENAME,
    build_chroma_index,
    load_chroma_index,
    read_chroma_manifest,
)
from tests.test_chroma_retrieval import RecordingEmbeddings, _passages, _write_chunks


class FailingEmbeddings(RecordingEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("synthetic embedding failure")


class ChromaIndexLifecycleTests(unittest.TestCase):
    def test_build_writes_manifest_last_and_loads_without_document_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())

            build_model = RecordingEmbeddings()
            build_chroma_index(
                chunks_path=chunks_path,
                index_dir=index_dir,
                embedding_model=build_model,
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
            )

            manifest_path = index_dir / CHROMA_MANIFEST_FILENAME
            manifest = read_chroma_manifest(manifest_path)
            self.assertEqual(
                manifest,
                {
                    "schema_version": CHROMA_INDEX_SCHEMA_VERSION,
                    "chunks_sha256": _sha256(chunks_path),
                    "chunk_count": 2,
                    "embedding_model": "fake-v1",
                    "embedding_dimensions": 8,
                    "embedding_template": "title_chunk_text_v1",
                },
            )
            self.assertEqual(len(build_model.document_inputs), 2)

            load_model = RecordingEmbeddings()
            retriever = load_chroma_index(
                chunks_path=chunks_path,
                index_dir=index_dir,
                embedding_model=load_model,
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
            )
            retriever.retrieve("rollback", top_k=1)

            self.assertEqual(load_model.document_inputs, [])
            self.assertEqual(load_model.query_inputs, ["rollback"])

    def test_build_fails_when_index_directory_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            index_dir.mkdir()

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                build_chroma_index(
                    chunks_path=chunks_path,
                    index_dir=index_dir,
                    embedding_model=RecordingEmbeddings(),
                    embedding_model_name="fake-v1",
                    embedding_dimensions=8,
                )

    def test_load_rejects_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            build_chroma_index(
                chunks_path=chunks_path,
                index_dir=index_dir,
                embedding_model=RecordingEmbeddings(),
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
            )
            (index_dir / CHROMA_MANIFEST_FILENAME).unlink()

            with self.assertRaisesRegex(FileNotFoundError, "manifest"):
                load_chroma_index(
                    chunks_path=chunks_path,
                    index_dir=index_dir,
                    embedding_model=RecordingEmbeddings(),
                    embedding_model_name="fake-v1",
                    embedding_dimensions=8,
                )

    def test_load_rejects_manifest_identity_mismatch(self) -> None:
        for field, value, pattern in [
            ("schema_version", "wrong", "schema_version"),
            ("chunks_sha256", "0" * 64, "chunks_sha256"),
            ("chunk_count", 99, "chunk_count"),
            ("embedding_model", "other-model", "embedding_model"),
            ("embedding_dimensions", 16, "embedding_dimensions"),
            ("embedding_template", "chunk_text_v1", "embedding_template"),
        ]:
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    chunks_path = root / "chunks.jsonl"
                    index_dir = root / "index"
                    _write_chunks(chunks_path, _passages())
                    build_chroma_index(
                        chunks_path=chunks_path,
                        index_dir=index_dir,
                        embedding_model=RecordingEmbeddings(),
                        embedding_model_name="fake-v1",
                        embedding_dimensions=8,
                    )
                    manifest_path = index_dir / CHROMA_MANIFEST_FILENAME
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    manifest[field] = value
                    manifest_path.write_text(
                        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )

                    with self.assertRaisesRegex(ValueError, pattern):
                        load_chroma_index(
                            chunks_path=chunks_path,
                            index_dir=index_dir,
                            embedding_model=RecordingEmbeddings(),
                            embedding_model_name="fake-v1",
                            embedding_dimensions=8,
                        )

    def test_load_rejects_chroma_id_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())
            build_chroma_index(
                chunks_path=chunks_path,
                index_dir=index_dir,
                embedding_model=RecordingEmbeddings(),
                embedding_model_name="fake-v1",
                embedding_dimensions=8,
            )
            chroma_dir = index_dir / CHROMA_DIRECTORY_NAME
            from langchain_chroma import Chroma

            vectorstore = Chroma(
                collection_name=DEFAULT_CHROMA_COLLECTION,
                embedding_function=RecordingEmbeddings(),
                persist_directory=str(chroma_dir),
                create_collection_if_not_exists=False,
            )
            vectorstore.delete(ids=[_passages()[0].id])

            with self.assertRaisesRegex(ValueError, "ID set mismatch|count mismatch"):
                load_chroma_index(
                    chunks_path=chunks_path,
                    index_dir=index_dir,
                    embedding_model=RecordingEmbeddings(),
                    embedding_model_name="fake-v1",
                    embedding_dimensions=8,
                )

    def test_embedding_failure_leaves_no_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            _write_chunks(chunks_path, _passages())

            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                build_chroma_index(
                    chunks_path=chunks_path,
                    index_dir=index_dir,
                    embedding_model=FailingEmbeddings(),
                    embedding_model_name="fake-v1",
                    embedding_dimensions=8,
                )

            self.assertFalse((index_dir / CHROMA_MANIFEST_FILENAME).exists())
            with self.assertRaisesRegex(FileNotFoundError, "manifest"):
                load_chroma_index(
                    chunks_path=chunks_path,
                    index_dir=index_dir,
                    embedding_model=RecordingEmbeddings(),
                    embedding_model_name="fake-v1",
                    embedding_dimensions=8,
                )


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
