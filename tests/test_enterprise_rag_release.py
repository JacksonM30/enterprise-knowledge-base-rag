from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from enterprise_rag.corpus.release import (
    ReleaseAsset,
    ensure_release_asset,
    select_core_questions,
    verify_release_asset,
)
from enterprise_rag.runners.pin_enterprise_rag_dataset import (
    pin_enterprise_rag_dataset,
)


class EnterpriseRagReleaseTests(unittest.TestCase):
    def test_verified_archive_checks_identity_and_document_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "confluence.zip"
            _write_zip(path, document_count=2)
            asset = _asset(
                path,
                kind="confluence_archive",
                expected_document_count=2,
            )

            verify_release_asset(asset)

    def test_existing_asset_mismatch_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text('{"question_id":"wrong"}\n', encoding="utf-8")
            original = path.read_bytes()
            asset = ReleaseAsset(
                name=path.name,
                kind="questions",
                url="https://example.invalid/questions.jsonl",
                path=path,
                size_bytes=1,
                sha256="0" * 64,
                expected_record_count=1,
            )

            with self.assertRaisesRegex(ValueError, "expected 1 bytes"):
                ensure_release_asset(asset)

            self.assertEqual(path.read_bytes(), original)

    def test_asset_rejects_hash_and_archive_count_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "confluence.zip"
            _write_zip(path, document_count=2)
            valid = _asset(
                path,
                kind="confluence_archive",
                expected_document_count=2,
            )

            with self.assertRaisesRegex(ValueError, "expected SHA256"):
                verify_release_asset(replace(valid, sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "expected 3 Confluence"):
                verify_release_asset(replace(valid, expected_document_count=3))

    def test_download_failure_leaves_no_final_or_partial_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            asset = ReleaseAsset(
                name=path.name,
                kind="questions",
                url="https://example.invalid/questions.jsonl",
                path=path,
                size_bytes=10,
                sha256="0" * 64,
                expected_record_count=1,
            )

            with patch(
                "enterprise_rag.corpus.release.urllib.request.urlopen",
                side_effect=RuntimeError("download failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "download failed"):
                    ensure_release_asset(asset)

            self.assertFalse(path.exists())
            self.assertEqual(list(path.parent.glob("*.part")), [])

    def test_core_selection_filters_without_manual_ids(self) -> None:
        questions = [
            _question("q1", "basic", ["confluence"], ["d1"]),
            _question("q2", "semantic", ["confluence"], ["d2"]),
            _question(
                "q3",
                "intra_document_reasoning",
                ["confluence"],
                ["d3"],
            ),
            _question("mixed", "basic", ["confluence", "slack"], ["d4"]),
            _question("multi", "basic", ["confluence"], ["d5", "d6"]),
            _question("advanced", "constrained", ["confluence"], ["d7"]),
        ]

        selected = select_core_questions(
            questions,
            source_types=["confluence"],
            gold_doc_count=1,
            allowed_question_types={
                "basic",
                "semantic",
                "intra_document_reasoning",
            },
            expected_question_count=3,
            expected_type_counts={
                "basic": 1,
                "semantic": 1,
                "intra_document_reasoning": 1,
            },
        )

        self.assertEqual([row["question_id"] for row in selected], ["q1", "q2", "q3"])

    def test_core_selection_rejects_duplicate_ids_and_count_drift(self) -> None:
        duplicate = _question("q1", "basic", ["confluence"], ["d1"])
        with self.assertRaisesRegex(ValueError, "Duplicate question_id"):
            select_core_questions(
                [duplicate, dict(duplicate)],
                source_types=["confluence"],
                gold_doc_count=1,
                allowed_question_types={"basic"},
                expected_question_count=1,
                expected_type_counts={"basic": 1},
            )

        with self.assertRaisesRegex(ValueError, "Expected 2 core questions"):
            select_core_questions(
                [duplicate],
                source_types=["confluence"],
                gold_doc_count=1,
                allowed_question_types={"basic"},
                expected_question_count=2,
                expected_type_counts={"basic": 2},
            )

    def test_pin_runner_is_deterministic_and_checks_gold_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_one = root / "slice_1.zip"
            archive_two = root / "slice_2.zip"
            _write_zip_docs(archive_one, ["d1", "d2"])
            _write_zip_docs(archive_two, ["d3"])
            questions_path = root / "questions.jsonl"
            questions = [
                _question("q1", "basic", ["confluence"], ["d1"]),
                _question("q2", "semantic", ["confluence"], ["d2"]),
                _question(
                    "q3",
                    "intra_document_reasoning",
                    ["confluence"],
                    ["d3"],
                ),
            ]
            questions_path.write_text(
                "".join(
                    json.dumps(row, separators=(",", ":")) + "\n"
                    for row in questions
                ),
                encoding="utf-8",
            )
            output_path = root / "outputs/core.jsonl"
            summary_path = root / "outputs/summary.json"
            config_path = root / "release.json"
            config_path.write_text(
                json.dumps(
                    {
                        "schema_version": "fixture",
                        "dataset": "fixture",
                        "release_tag": "v1",
                        "tag_commit": "abc",
                        "assets": [
                            _asset_config(
                                archive_one,
                                kind="confluence_archive",
                                expected_document_count=2,
                            ),
                            _asset_config(
                                archive_two,
                                kind="confluence_archive",
                                expected_document_count=1,
                            ),
                            _asset_config(
                                questions_path,
                                kind="questions",
                                expected_record_count=3,
                            ),
                        ],
                        "core_question_selection": {
                            "source_types": ["confluence"],
                            "gold_doc_count": 1,
                            "allowed_question_types": [
                                "basic",
                                "semantic",
                                "intra_document_reasoning",
                            ],
                            "expected_question_count": 3,
                            "expected_type_counts": {
                                "basic": 1,
                                "semantic": 1,
                                "intra_document_reasoning": 1,
                            },
                            "output_path": str(output_path),
                            "summary_output_path": str(summary_path),
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            pin_enterprise_rag_dataset(config_path)
            first_output = output_path.read_bytes()
            first_summary = summary_path.read_bytes()
            pin_enterprise_rag_dataset(config_path)

            self.assertEqual(output_path.read_bytes(), first_output)
            self.assertEqual(summary_path.read_bytes(), first_summary)
            summary = json.loads(first_summary)
            self.assertEqual(summary["question_count"], 3)
            self.assertEqual(summary["unique_gold_doc_count"], 3)
            self.assertEqual(
                summary["output_sha256"],
                hashlib.sha256(first_output).hexdigest(),
            )


def _asset(
    path: Path,
    *,
    kind: str,
    expected_document_count: int | None = None,
) -> ReleaseAsset:
    content = path.read_bytes()
    return ReleaseAsset(
        name=path.name,
        kind=kind,
        url="https://example.invalid/asset",
        path=path,
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        expected_document_count=expected_document_count,
    )


def _write_zip(path: Path, *, document_count: int) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(document_count):
            archive.writestr(
                f"confluence/doc_{index}__title-{index}.txt",
                f"Title {index}\n\nBody",
            )


def _write_zip_docs(path: Path, doc_ids: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for doc_id in doc_ids:
            archive.writestr(
                f"confluence/{doc_id}__title-{doc_id}.txt",
                f"Title {doc_id}\n\nBody",
            )


def _asset_config(
    path: Path,
    *,
    kind: str,
    expected_document_count: int | None = None,
    expected_record_count: int | None = None,
) -> dict:
    content = path.read_bytes()
    result = {
        "name": path.name,
        "kind": kind,
        "url": "https://example.invalid/asset",
        "path": str(path),
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    if expected_document_count is not None:
        result["expected_document_count"] = expected_document_count
    if expected_record_count is not None:
        result["expected_record_count"] = expected_record_count
    return result


def _question(
    question_id: str,
    question_type: str,
    source_types: list[str],
    expected_doc_ids: list[str],
) -> dict:
    return {
        "question_id": question_id,
        "question_type": question_type,
        "source_types": source_types,
        "question": f"Question {question_id}",
        "expected_doc_ids": expected_doc_ids,
        "gold_answer": "Answer",
        "answer_facts": ["Fact"],
    }


if __name__ == "__main__":
    unittest.main()
