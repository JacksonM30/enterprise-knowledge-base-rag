from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.corpus.chunking import (
    ChunkingConfig,
    build_chunks_from_manifest,
    load_manifest,
    write_chunks_jsonl,
)


class ChunkingTests(unittest.TestCase):
    def test_short_doc_produces_one_chunk_with_manifest_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "doc.txt"
            text = "Title\n\nThis is a short document."
            source.write_text(text, encoding="utf-8")
            manifest = [_manifest_record(root, source, text)]

            chunks = build_chunks_from_manifest(
                manifest,
                project_root=root,
                config=ChunkingConfig(chunk_size=1000, chunk_overlap=150),
            )

            self.assertEqual(len(chunks), 1)
            chunk = chunks[0].to_jsonable()
            self.assertEqual(chunk["chunk_id"], "doc_1::chunk_0000")
            self.assertEqual(chunk["doc_id"], "doc_1")
            self.assertEqual(chunk["source_type"], "confluence")
            self.assertEqual(chunk["source_path"], "doc.txt")
            self.assertEqual(chunk["title"], "Title")
            self.assertEqual(chunk["heading_path"], [])
            self.assertEqual(chunk["chunk_index"], 0)
            self.assertEqual(chunk["text"], text)
            self.assertEqual(chunk["char_count"], len(text))
            self.assertIsNone(chunk["token_count"])
            self.assertEqual(chunk["content_hash"], hashlib.sha256(text.encode()).hexdigest())
            self.assertEqual(chunk["metadata"]["role"], "gold")
            self.assertEqual(chunk["metadata"]["splitter"], "langchain_recursive_character")
            self.assertEqual(chunk["metadata"]["chunk_size"], 1000)
            self.assertEqual(chunk["metadata"]["chunk_overlap"], 150)
            self.assertNotIn("content", chunk)

    def test_long_doc_produces_stable_overlapping_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "doc.txt"
            paragraphs = [f"Paragraph {idx} " + ("alpha beta gamma " * 12) for idx in range(20)]
            text = "\n\n".join(paragraphs)
            source.write_text(text, encoding="utf-8")

            chunks = build_chunks_from_manifest(
                [_manifest_record(root, source, text)],
                project_root=root,
                config=ChunkingConfig(chunk_size=220, chunk_overlap=60),
            )

            self.assertGreater(len(chunks), 1)
            self.assertEqual(
                [chunk.chunk_id for chunk in chunks[:3]],
                ["doc_1::chunk_0000", "doc_1::chunk_0001", "doc_1::chunk_0002"],
            )
            self.assertTrue(all(chunk.text.strip() for chunk in chunks))
            self.assertTrue(all(chunk.char_count <= 220 for chunk in chunks))
            adjacent_pairs = zip(chunks, chunks[1:])
            self.assertTrue(
                any(left.text[-30:] in right.text for left, right in adjacent_pairs),
                "expected at least one adjacent chunk to overlap",
            )

    def test_standalone_title_chunk_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "doc.txt"
            text = "Title\n\n" + ("word " * 180)
            source.write_text(text, encoding="utf-8")

            chunks = build_chunks_from_manifest(
                [_manifest_record(root, source, text)],
                project_root=root,
                config=ChunkingConfig(chunk_size=500, chunk_overlap=50),
            )

            self.assertEqual(chunks[0].text, "Title")
            self.assertTrue(chunks[1].text.startswith("word"))

    def test_missing_source_path_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = [
                {
                    "doc_id": "doc_1",
                    "title": "Missing",
                    "source_type": "confluence",
                    "source_path": "missing.txt",
                    "content_hash": "abc",
                    "metadata": {},
                }
            ]
            with self.assertRaisesRegex(FileNotFoundError, "source_path"):
                build_chunks_from_manifest(manifest, project_root=root)

    def test_load_and_write_chunks_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "doc.txt"
            text = "Title\n\nBody"
            source.write_text(text, encoding="utf-8")
            manifest_path = root / "manifest.jsonl"
            manifest_path.write_text(
                json.dumps(_manifest_record(root, source, text)) + "\n",
                encoding="utf-8",
            )

            manifest = load_manifest(manifest_path)
            chunks = build_chunks_from_manifest(manifest, project_root=root)
            output_path = write_chunks_jsonl(chunks, root / "chunks.jsonl")
            rows = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(rows), 1)
            self.assertIn("text", rows[0])


def _manifest_record(root: Path, source: Path, text: str) -> dict[str, object]:
    return {
        "doc_id": "doc_1",
        "title": "Title",
        "source_type": "confluence",
        "source_path": source.relative_to(root).as_posix(),
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "metadata": {
            "corpus_name": "fixture",
            "role": "gold",
            "question_ids": ["q1"],
        },
    }


if __name__ == "__main__":
    unittest.main()
