from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from enterprise_rag.corpus.enterprise_rag import (
    SourceArchive,
    build_mini_corpus_manifest,
    expected_doc_ids_by_question,
    scan_zip_sources,
    select_mini_corpus_sources,
)


class EnterpriseRagCorpusTest(unittest.TestCase):
    def test_build_manifest_extracts_gold_and_distractors_without_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path = root / "confluence.zip"
            contents = {
                "confluence/dsid_gold1__gold-one.txt": "Gold One\n\nPurpose\nGold body one.",
                "confluence/dsid_gold2__gold-two.txt": "Gold Two\n\nPurpose\nGold body two.",
                "confluence/dsid_dist1__dist-one.txt": "Dist One\n\nBody.",
                "confluence/dsid_dist2__dist-two.txt": "Dist Two\n\nBody.",
            }
            with zipfile.ZipFile(archive_path, "w") as zf:
                for name, text in contents.items():
                    zf.writestr(name, text)

            questions = [
                {"question_id": "q1", "expected_doc_ids": ["dsid_gold1"]},
                {"question_id": "q2", "expected_doc_ids": ["dsid_gold2"]},
            ]
            sources = scan_zip_sources(
                [SourceArchive(archive_path)],
                source_type="confluence",
            )
            selected = select_mini_corpus_sources(
                sources_by_doc_id=sources,
                gold_doc_ids_by_question=expected_doc_ids_by_question(questions),
                distractor_count=1,
            )
            manifest_path = root / "outputs/manifest.jsonl"
            records = build_mini_corpus_manifest(
                selected_sources=selected,
                raw_output_dir=root / "raw/confluence",
                manifest_output_path=manifest_path,
                project_root=root,
                corpus_name="fixture_corpus",
            )

            self.assertEqual(len(records), 3)
            rows = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 3)
            self.assertFalse(any("text" in row or "content" in row for row in rows))
            self.assertEqual(
                [row["metadata"]["role"] for row in rows],
                ["gold", "gold", "distractor"],
            )

            first = rows[0]
            raw_path = root / first["source_path"]
            self.assertTrue(raw_path.exists())
            self.assertEqual(first["title"], "Gold One")
            self.assertEqual(
                first["content_hash"],
                hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(first["metadata"]["question_ids"], ["q1"])
            self.assertEqual(first["metadata"]["source_archive_member"], "confluence/dsid_gold1__gold-one.txt")

    def test_missing_gold_doc_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path = root / "confluence.zip"
            with zipfile.ZipFile(archive_path, "w") as zf:
                zf.writestr("confluence/dsid_dist1__dist-one.txt", "Dist One\n\nBody.")

            sources = scan_zip_sources(
                [SourceArchive(archive_path)],
                source_type="confluence",
            )
            with self.assertRaisesRegex(ValueError, "Missing expected gold documents"):
                select_mini_corpus_sources(
                    sources_by_doc_id=sources,
                    gold_doc_ids_by_question={"dsid_missing": ["q1"]},
                    distractor_count=0,
                )


if __name__ == "__main__":
    unittest.main()
