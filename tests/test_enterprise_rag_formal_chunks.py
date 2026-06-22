from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.runners.build_enterprise_rag_formal_chunks import (
    build_enterprise_rag_formal_chunks,
)


class EnterpriseRagFormalChunksTests(unittest.TestCase):
    def test_runner_builds_deterministic_chunks_summary_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, manifest_summary_path = _write_manifest_fixture(root)
            core_path = root / "outputs/core.jsonl"
            core_path.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "expected_doc_ids": ["doc_b"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            config_path = root / "chunking.json"
            config_path.write_text(
                json.dumps(
                    _config(
                        manifest_path,
                        manifest_summary_path,
                        core_path,
                    ),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            chunks_path, summary_path, audit_path = (
                build_enterprise_rag_formal_chunks(
                    config_path,
                    project_root=root,
                )
            )
            first_chunks = chunks_path.read_bytes()
            first_summary = summary_path.read_bytes()
            first_audit = audit_path.read_bytes()
            build_enterprise_rag_formal_chunks(
                config_path,
                project_root=root,
            )

            self.assertEqual(chunks_path.read_bytes(), first_chunks)
            self.assertEqual(summary_path.read_bytes(), first_summary)
            self.assertEqual(audit_path.read_bytes(), first_audit)

            rows = [
                json.loads(line)
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                sorted({row["doc_id"] for row in rows}),
                ["doc_a", "doc_b", "doc_c"],
            )
            self.assertTrue(all(row["text"] not in {"Title A", "Title B", "Title C"} for row in rows))
            self.assertTrue(all(row["metadata"].keys() == {"archive_id"} for row in rows))
            self.assertTrue(all("chunk_content_hash" in row for row in rows))
            self.assertTrue(all("source_start_char" in row for row in rows))

            summary = json.loads(first_summary)
            self.assertEqual(summary["document_count"], 3)
            self.assertEqual(summary["chunked_document_count"], 3)
            self.assertEqual(summary["integrity"]["empty_chunk_count"], 0)
            self.assertEqual(summary["integrity"]["title_only_chunk_count"], 0)
            self.assertEqual(summary["integrity"]["offset_mismatch_count"], 0)
            self.assertEqual(
                summary["chunks_sha256"],
                hashlib.sha256(first_chunks).hexdigest(),
            )

            audit = json.loads(first_audit)
            self.assertEqual(audit["selection"]["total_document_count"], 3)
            self.assertEqual(audit["selection"]["core_gold_document_count"], 1)
            self.assertEqual(len(audit["documents"]), 3)

    def test_runner_rejects_manifest_summary_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, manifest_summary_path = _write_manifest_fixture(root)
            summary = json.loads(manifest_summary_path.read_text(encoding="utf-8"))
            summary["manifest_sha256"] = "0" * 64
            manifest_summary_path.write_text(
                json.dumps(summary),
                encoding="utf-8",
            )
            core_path = root / "outputs/core.jsonl"
            core_path.write_text(
                '{"question_id":"q1","expected_doc_ids":["doc_a"]}\n',
                encoding="utf-8",
            )
            config_path = root / "chunking.json"
            config_path.write_text(
                json.dumps(
                    _config(
                        manifest_path,
                        manifest_summary_path,
                        core_path,
                    )
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Manifest SHA256"):
                build_enterprise_rag_formal_chunks(
                    config_path,
                    project_root=root,
                )

    def test_runner_rejects_splitter_provenance_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, manifest_summary_path = _write_manifest_fixture(root)
            core_path = root / "outputs/core.jsonl"
            core_path.write_text(
                '{"question_id":"q1","expected_doc_ids":["doc_a"]}\n',
                encoding="utf-8",
            )
            config = _config(
                manifest_path,
                manifest_summary_path,
                core_path,
            )
            config["splitter"]["name"] = "different_splitter"
            config_path = root / "chunking.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "splitter name"):
                build_enterprise_rag_formal_chunks(
                    config_path,
                    project_root=root,
                )


def _write_manifest_fixture(root: Path) -> tuple[Path, Path]:
    raw_dir = root / "data"
    raw_dir.mkdir()
    rows = []
    for doc_id, title, repeat in [
        ("doc_a", "Title A", 8),
        ("doc_b", "Title B", 30),
        ("doc_c", "Title C", 60),
    ]:
        source_path = raw_dir / f"{doc_id}.txt"
        source_bytes = (
            f"{title}\n\n" + (f"Body for {doc_id}. " * repeat)
        ).encode("utf-8")
        source_path.write_bytes(source_bytes)
        rows.append(
            {
                "doc_id": doc_id,
                "title": title,
                "source_type": "confluence",
                "source_path": source_path.relative_to(root).as_posix(),
                "content_hash": hashlib.sha256(source_bytes).hexdigest(),
                "metadata": {"archive_id": "fixture.zip"},
            }
        )
    manifest_path = root / "outputs/manifest.jsonl"
    manifest_path.parent.mkdir()
    manifest_path.write_text(
        "".join(
            json.dumps(row, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    summary_path = root / "outputs/manifest_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": "manifest_summary_v1",
                "corpus_name": "fixture",
                "corpus_version": "v1",
                "manifest_sha256": _sha256(manifest_path),
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, summary_path


def _config(
    manifest_path: Path,
    manifest_summary_path: Path,
    core_path: Path,
) -> dict:
    output_dir = manifest_path.parent
    return {
        "schema_version": "chunking_config_v1",
        "corpus_version": "v1",
        "chunker_version": "fixture_chunker_v1",
        "manifest_path": str(manifest_path),
        "manifest_summary_path": str(manifest_summary_path),
        "core_questions_path": str(core_path),
        "chunks_output_path": str(output_dir / "chunks.jsonl"),
        "summary_output_path": str(output_dir / "chunks_summary.json"),
        "audit_output_path": str(output_dir / "chunks_audit.json"),
        "splitter": {
            "name": "langchain_recursive_character",
            "chunk_size": 120,
            "chunk_overlap": 20,
            "separators": ["\n\n", "\n", ". ", " ", ""],
            "title_handling": "exclude_first_non_empty_line",
        },
        "audit_sample": {
            "total_document_count": 3,
            "core_gold_document_count": 1,
            "context_chars": 20,
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
