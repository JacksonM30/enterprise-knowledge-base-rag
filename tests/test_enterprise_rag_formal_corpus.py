from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from enterprise_rag.corpus.enterprise_rag import (
    SourceArchive,
    build_formal_corpus_manifest,
    scan_zip_sources,
)
from enterprise_rag.runners.build_enterprise_rag_formal_corpus import (
    build_enterprise_rag_formal_corpus,
)


class EnterpriseRagFormalCorpusTests(unittest.TestCase):
    def test_builder_preserves_raw_bytes_and_writes_stable_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_one = root / "slice_1.zip"
            archive_two = root / "slice_2.zip"
            contents = {
                "confluence/dsid_b__second.txt": b"Second Title\n\nSecond body.\n",
                "confluence/dsid_a__first.txt": b"\nFirst Title\n\nFirst body.\n",
            }
            _write_archive(
                archive_one,
                [
                    (
                        "confluence/dsid_b__second.txt",
                        contents["confluence/dsid_b__second.txt"],
                    )
                ],
            )
            _write_archive(
                archive_two,
                [
                    (
                        "confluence/dsid_a__first.txt",
                        contents["confluence/dsid_a__first.txt"],
                    )
                ],
            )
            archives = [
                SourceArchive(archive_one, "https://example.invalid/slice_1.zip"),
                SourceArchive(archive_two, "https://example.invalid/slice_2.zip"),
            ]
            sources = scan_zip_sources(archives, source_type="confluence")
            manifest_path = root / "outputs/manifest.jsonl"
            raw_output_dir = root / "data/confluence"
            kwargs = {
                "sources_by_doc_id": sources,
                "raw_output_dir": raw_output_dir,
                "manifest_output_path": manifest_path,
                "project_root": root,
                "expected_document_count": 2,
            }

            records = build_formal_corpus_manifest(**kwargs)
            first_manifest = manifest_path.read_bytes()
            build_formal_corpus_manifest(**kwargs)

            self.assertEqual(manifest_path.read_bytes(), first_manifest)
            self.assertEqual([record.doc_id for record in records], ["dsid_a", "dsid_b"])
            rows = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertFalse(any("text" in row for row in rows))
            self.assertEqual(rows[0]["title"], "First Title")
            self.assertEqual(
                rows[0]["metadata"],
                {
                    "archive_id": "slice_2.zip",
                    "source_archive_member": "confluence/dsid_a__first.txt",
                },
            )
            for row in rows:
                output_path = root / row["source_path"]
                member = row["metadata"]["source_archive_member"]
                self.assertEqual(output_path.read_bytes(), contents[member])
                self.assertEqual(
                    row["content_hash"],
                    hashlib.sha256(contents[member]).hexdigest(),
                )

    def test_builder_rejects_count_drift_and_unexpected_raw_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "slice.zip"
            _write_archive(
                archive,
                [("confluence/dsid_a__first.txt", b"First Title\n\nBody")],
            )
            sources = scan_zip_sources(
                [SourceArchive(archive)],
                source_type="confluence",
            )
            kwargs = _builder_kwargs(root, archive, sources)
            with self.assertRaisesRegex(ValueError, "Expected 2 source documents"):
                build_formal_corpus_manifest(
                    **kwargs,
                    expected_document_count=2,
                )

            raw_dir = root / "data/confluence"
            raw_dir.mkdir(parents=True)
            (raw_dir / "stale.txt").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected .txt files"):
                build_formal_corpus_manifest(
                    **kwargs,
                    expected_document_count=1,
                )

    def test_runner_builds_summary_and_checks_core_gold_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_one = root / "slice_1.zip"
            archive_two = root / "slice_2.zip"
            _write_archive(
                archive_one,
                [("confluence/dsid_a__first.txt", b"First Title\n\nBody")],
            )
            _write_archive(
                archive_two,
                [("confluence/dsid_b__second.txt", b"Second Title\n\nBody")],
            )
            core_path = root / "outputs/core_questions.jsonl"
            core_path.parent.mkdir(parents=True)
            core_path.write_text(
                json.dumps(
                    {
                        "question_id": "q1",
                        "expected_doc_ids": ["dsid_b"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            config_path = root / "release.json"
            config_path.write_text(
                json.dumps(
                    _runner_config(
                        archive_one,
                        archive_two,
                        core_path,
                    ),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            manifest_path, summary_path = build_enterprise_rag_formal_corpus(
                config_path,
                project_root=root,
            )
            first_manifest = manifest_path.read_bytes()
            first_summary = summary_path.read_bytes()
            build_enterprise_rag_formal_corpus(config_path, project_root=root)

            self.assertEqual(manifest_path.read_bytes(), first_manifest)
            self.assertEqual(summary_path.read_bytes(), first_summary)
            summary = json.loads(first_summary)
            self.assertEqual(summary["document_count"], 2)
            self.assertEqual(summary["unique_doc_id_count"], 2)
            self.assertEqual(summary["core_gold_doc_count"], 1)
            self.assertEqual(summary["missing_core_gold_doc_ids"], [])
            self.assertEqual(
                summary["archives"]["slice_1.zip"]["document_count"],
                1,
            )
            self.assertEqual(
                summary["archives"]["slice_2.zip"]["sha256"],
                _sha256(archive_two),
            )
            self.assertEqual(
                summary["manifest_sha256"],
                hashlib.sha256(first_manifest).hexdigest(),
            )

            core_path.write_text(
                json.dumps(
                    {
                        "question_id": "q_missing",
                        "expected_doc_ids": ["dsid_missing"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "missing from formal manifest",
            ):
                build_enterprise_rag_formal_corpus(
                    config_path,
                    project_root=root,
                )


def _builder_kwargs(
    root: Path,
    archive: Path,
    sources: dict,
) -> dict:
    return {
        "sources_by_doc_id": sources,
        "raw_output_dir": root / "data/confluence",
        "manifest_output_path": root / "outputs/manifest.jsonl",
        "project_root": root,
    }


def _runner_config(
    archive_one: Path,
    archive_two: Path,
    core_path: Path,
) -> dict:
    return {
        "schema_version": "release_v1",
        "dataset": "fixture",
        "release_tag": "v1.0.0",
        "tag_commit": "abc123",
        "assets": [
            _asset_config(archive_one, expected_document_count=1),
            _asset_config(archive_two, expected_document_count=1),
        ],
        "core_question_selection": {
            "output_path": str(core_path),
        },
        "formal_corpus": {
            "schema_version": "manifest_v1",
            "corpus_name": "formal",
            "corpus_version": "v1",
            "source_type": "confluence",
            "expected_document_count": 2,
            "raw_output_dir": "data/formal/confluence",
            "manifest_output_path": "outputs/formal/manifest.jsonl",
            "summary_output_path": "outputs/formal/manifest_summary.json",
        },
    }


def _asset_config(path: Path, *, expected_document_count: int) -> dict:
    return {
        "name": path.name,
        "kind": "confluence_archive",
        "url": f"https://example.invalid/{path.name}",
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "expected_document_count": expected_document_count,
    }


def _write_archive(path: Path, members: list[tuple[str, bytes]]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members:
            archive.writestr(name, content)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
