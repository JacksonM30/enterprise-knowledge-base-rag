from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.corpus.chunking import (
    TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE,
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
            self.assertEqual(
                chunk["chunk_content_hash"],
                hashlib.sha256(text.encode()).hexdigest(),
            )
            self.assertEqual(chunk["source_start_char"], 0)
            self.assertEqual(chunk["source_end_char"], len(text))
            self.assertEqual(chunk["metadata"]["role"], "gold")
            self.assertEqual(chunk["metadata"]["splitter"], "langchain_recursive_character")
            self.assertEqual(chunk["metadata"]["chunk_size"], 1000)
            self.assertEqual(chunk["metadata"]["chunk_overlap"], 150)
            self.assertEqual(chunk["metadata"]["title_handling"], "preserve")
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

    def test_formal_mode_excludes_title_and_preserves_absolute_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "doc.txt"
            source_bytes = (
                "\r\nTitle with Unicode \u03bb\r\n\r\n"
                + ("Body sentence. " * 90)
            ).encode("utf-8")
            source.write_bytes(source_bytes)
            source_text = source_bytes.decode("utf-8")

            chunks = build_chunks_from_manifest(
                [_manifest_record(root, source, source_text, source_bytes)],
                project_root=root,
                config=ChunkingConfig(
                    chunk_size=240,
                    chunk_overlap=40,
                    title_handling=(
                        TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE
                    ),
                    include_config_metadata=False,
                ),
            )

            self.assertGreater(len(chunks), 1)
            self.assertTrue(all(chunk.text != "Title with Unicode \u03bb" for chunk in chunks))
            self.assertTrue(all("splitter" not in chunk.metadata for chunk in chunks))
            for chunk in chunks:
                self.assertEqual(
                    source_text[chunk.source_start_char:chunk.source_end_char],
                    chunk.text,
                )
                self.assertEqual(
                    chunk.chunk_content_hash,
                    hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
                )

    def test_content_hash_mismatch_fails_before_chunking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "doc.txt"
            source.write_text("Title\n\nBody", encoding="utf-8")
            manifest = _manifest_record(root, source, "Title\n\nBody")
            manifest["content_hash"] = "0" * 64

            with self.assertRaisesRegex(ValueError, "content_hash mismatch"):
                build_chunks_from_manifest([manifest], project_root=root)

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


def _manifest_record(
    root: Path,
    source: Path,
    text: str,
    source_bytes: bytes | None = None,
) -> dict[str, object]:
    return {
        "doc_id": "doc_1",
        "title": "Title",
        "source_type": "confluence",
        "source_path": source.relative_to(root).as_posix(),
        "content_hash": hashlib.sha256(
            source_bytes if source_bytes is not None else text.encode()
        ).hexdigest(),
        "metadata": {
            "corpus_name": "fixture",
            "role": "gold",
            "question_ids": ["q1"],
        },
    }


if __name__ == "__main__":
    unittest.main()
