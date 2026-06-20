"""Versioned EnterpriseRAG release assets and formal question selection."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ReleaseAsset:
    name: str
    kind: str
    url: str
    path: Path
    size_bytes: int
    sha256: str
    expected_document_count: int | None = None
    expected_record_count: int | None = None


def ensure_release_asset(asset: ReleaseAsset) -> Path:
    """Return a verified local asset, downloading atomically when absent."""
    if asset.path.exists():
        verify_release_asset(asset)
        return asset.path

    asset.path.parent.mkdir(parents=True, exist_ok=True)
    _download_verified_asset(asset)

    verify_release_asset(asset)
    return asset.path


def verify_release_asset(asset: ReleaseAsset) -> None:
    """Validate byte identity and asset-specific record counts."""
    verify_file_identity(
        asset.path,
        expected_size=asset.size_bytes,
        expected_sha256=asset.sha256,
    )
    if asset.kind == "confluence_archive":
        count = count_confluence_documents(asset.path)
        if count != asset.expected_document_count:
            raise ValueError(
                f"{asset.path}: expected {asset.expected_document_count} "
                f"Confluence documents, found {count}"
            )
    elif asset.kind == "questions":
        count = count_jsonl_records(asset.path)
        if count != asset.expected_record_count:
            raise ValueError(
                f"{asset.path}: expected {asset.expected_record_count} "
                f"question records, found {count}"
            )


def verify_file_identity(
    path: Path,
    *,
    expected_size: int,
    expected_sha256: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"{path}: expected {expected_size} bytes, found {actual_size}"
        )
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{path}: expected SHA256 {expected_sha256}, found {actual_sha256}"
        )


def count_confluence_documents(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        return sum(
            member.startswith("confluence/") and member.endswith(".txt")
            for member in archive.namelist()
        )


def count_jsonl_records(path: Path) -> int:
    return len(load_jsonl(path))


def select_core_questions(
    questions: Iterable[dict[str, Any]],
    *,
    source_types: list[str],
    gold_doc_count: int,
    allowed_question_types: set[str],
    expected_question_count: int,
    expected_type_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Select the deterministic single-gold Confluence core question set."""
    selected: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()
    for row in questions:
        question_id = str(row["question_id"])
        if question_id in seen_question_ids:
            raise ValueError(f"Duplicate question_id: {question_id}")
        seen_question_ids.add(question_id)
        if row.get("source_types") != source_types:
            continue
        if row.get("question_type") not in allowed_question_types:
            continue
        if len(row.get("expected_doc_ids") or []) != gold_doc_count:
            continue
        selected.append(row)

    actual_type_counts: dict[str, int] = {}
    for row in selected:
        question_type = str(row["question_type"])
        actual_type_counts[question_type] = actual_type_counts.get(question_type, 0) + 1
    if len(selected) != expected_question_count:
        raise ValueError(
            f"Expected {expected_question_count} core questions, found {len(selected)}"
        )
    if actual_type_counts != expected_type_counts:
        raise ValueError(
            f"Expected core type counts {expected_type_counts}, "
            f"found {actual_type_counts}"
        )
    return selected


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no JSONL records")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified_asset(asset: ReleaseAsset, *, attempts: int = 3) -> None:
    last_error: OSError | ValueError | None = None
    request = urllib.request.Request(
        asset.url,
        headers={"User-Agent": "enterprise-rag-dataset-pinner/1.0"},
    )
    for _ in range(attempts):
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=asset.path.parent,
                prefix=f".{asset.name}.",
                suffix=".part",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                with urllib.request.urlopen(request) as response:
                    while chunk := response.read(1024 * 1024):
                        temporary.write(chunk)
            verify_file_identity(
                temporary_path,
                expected_size=asset.size_bytes,
                expected_sha256=asset.sha256,
            )
            os.replace(temporary_path, asset.path)
            return
        except (OSError, ValueError) as exc:
            last_error = exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    if last_error is not None:
        raise last_error
