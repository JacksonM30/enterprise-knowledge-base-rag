"""EnterpriseRAG-Bench mini corpus and raw text manifest helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class SourceArchive:
    """A local release archive and optional download URL."""

    path: Path
    url: str | None = None


@dataclass(frozen=True)
class EnterpriseDocumentSource:
    """A source document found inside an EnterpriseRAG release archive."""

    doc_id: str
    source_type: str
    archive_path: Path
    archive_member: str
    archive_url: str | None = None


@dataclass(frozen=True)
class EnterpriseManifestRecord:
    """Manifest row for a local raw text source document."""

    doc_id: str
    title: str
    source_type: str
    source_path: str
    content_hash: str
    metadata: dict[str, Any]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "content_hash": self.content_hash,
            "metadata": self.metadata,
        }


def load_selected_questions(path: Path) -> list[dict[str, Any]]:
    """Load selected EnterpriseRAG questions from JSONL."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    if not rows:
        raise ValueError(f"No selected questions loaded from {path}")
    return rows


def expected_doc_ids_by_question(
    questions: Iterable[dict[str, Any]],
) -> dict[str, list[str]]:
    """Return doc_id -> selected question IDs that expect that document."""
    by_doc_id: dict[str, list[str]] = {}
    for row in questions:
        question_id = str(row["question_id"])
        for doc_id in row.get("expected_doc_ids") or []:
            by_doc_id.setdefault(str(doc_id), []).append(question_id)
    if not by_doc_id:
        raise ValueError("Selected questions do not contain expected_doc_ids")
    return by_doc_id


def ensure_source_archives(archives: Iterable[SourceArchive]) -> list[SourceArchive]:
    """Ensure configured source archives exist locally, downloading if needed."""
    ensured: list[SourceArchive] = []
    for archive in archives:
        if archive.path.exists():
            ensured.append(archive)
            continue
        if not archive.url:
            raise FileNotFoundError(f"Missing source archive and no URL configured: {archive.path}")
        archive.path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(archive.url) as response, archive.path.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        ensured.append(archive)
    return ensured


def scan_zip_sources(
    archives: Iterable[SourceArchive],
    *,
    source_type: str,
) -> dict[str, EnterpriseDocumentSource]:
    """Scan release archives for text documents keyed by upstream doc_id."""
    sources: dict[str, EnterpriseDocumentSource] = {}
    prefix = f"{source_type}/"
    for archive in archives:
        with zipfile.ZipFile(archive.path) as zf:
            for member in zf.namelist():
                if not member.startswith(prefix) or not member.endswith(".txt"):
                    continue
                filename = Path(member).name
                if "__" not in filename:
                    continue
                doc_id = filename.split("__", 1)[0]
                if doc_id in sources:
                    raise ValueError(f"Duplicate doc_id across source archives: {doc_id}")
                sources[doc_id] = EnterpriseDocumentSource(
                    doc_id=doc_id,
                    source_type=source_type,
                    archive_path=archive.path,
                    archive_member=member,
                    archive_url=archive.url,
                )
    if not sources:
        raise ValueError(f"No {source_type} .txt documents found in source archives")
    return sources


def select_mini_corpus_sources(
    *,
    sources_by_doc_id: dict[str, EnterpriseDocumentSource],
    gold_doc_ids_by_question: dict[str, list[str]],
    distractor_count: int,
) -> list[tuple[EnterpriseDocumentSource, str, list[str]]]:
    """Select all gold docs plus deterministic same-source distractors."""
    if distractor_count < 0:
        raise ValueError("distractor_count must be >= 0")

    missing = sorted(set(gold_doc_ids_by_question) - set(sources_by_doc_id))
    if missing:
        raise ValueError(f"Missing expected gold documents: {missing}")

    selected: list[tuple[EnterpriseDocumentSource, str, list[str]]] = []
    gold_doc_ids = set(gold_doc_ids_by_question)
    for doc_id in sorted(gold_doc_ids):
        selected.append((sources_by_doc_id[doc_id], "gold", sorted(gold_doc_ids_by_question[doc_id])))

    distractor_ids = [
        doc_id for doc_id in sorted(sources_by_doc_id)
        if doc_id not in gold_doc_ids
    ][:distractor_count]
    for doc_id in distractor_ids:
        selected.append((sources_by_doc_id[doc_id], "distractor", []))

    if len(distractor_ids) < distractor_count:
        raise ValueError(
            f"Only selected {len(distractor_ids)} distractors, requested {distractor_count}"
        )
    return selected


def build_mini_corpus_manifest(
    *,
    selected_sources: Iterable[tuple[EnterpriseDocumentSource, str, list[str]]],
    raw_output_dir: Path,
    manifest_output_path: Path,
    project_root: Path,
    corpus_name: str,
) -> list[EnterpriseManifestRecord]:
    """Extract local raw text files and write a JSONL manifest without full text."""
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    manifest_output_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[EnterpriseManifestRecord] = []
    for source, role, question_ids in selected_sources:
        text_bytes = _read_zip_member(source.archive_path, source.archive_member)
        output_path = raw_output_dir / Path(source.archive_member).name
        output_path.write_bytes(text_bytes)
        text = text_bytes.decode("utf-8")

        records.append(
            EnterpriseManifestRecord(
                doc_id=source.doc_id,
                title=first_non_empty_line(text),
                source_type=source.source_type,
                source_path=relative_posix_path(output_path, project_root),
                content_hash=hashlib.sha256(text_bytes).hexdigest(),
                metadata={
                    "corpus_name": corpus_name,
                    "role": role,
                    "question_ids": question_ids,
                    "source_archive": relative_posix_path(source.archive_path, project_root),
                    "source_archive_member": source.archive_member,
                },
            )
        )

    with manifest_output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    return records


def build_formal_corpus_manifest(
    *,
    sources_by_doc_id: dict[str, EnterpriseDocumentSource],
    raw_output_dir: Path,
    manifest_output_path: Path,
    project_root: Path,
    expected_document_count: int,
) -> list[EnterpriseManifestRecord]:
    """Extract every source document and write a deterministic formal manifest."""
    if len(sources_by_doc_id) != expected_document_count:
        raise ValueError(
            f"Expected {expected_document_count} source documents, "
            f"found {len(sources_by_doc_id)}"
        )

    raw_output_dir.mkdir(parents=True, exist_ok=True)
    manifest_output_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[EnterpriseManifestRecord] = []
    expected_output_paths: set[Path] = set()
    archive_paths = {
        source.archive_path.resolve() for source in sources_by_doc_id.values()
    }
    with ExitStack() as stack:
        archives = {
            path: stack.enter_context(zipfile.ZipFile(path))
            for path in sorted(archive_paths)
        }
        for doc_id in sorted(sources_by_doc_id):
            source = sources_by_doc_id[doc_id]
            archive_path = source.archive_path.resolve()

            text_bytes = archives[archive_path].read(source.archive_member)
            try:
                text = text_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"{source.archive_path}:{source.archive_member}: invalid UTF-8"
                ) from exc

            output_path = raw_output_dir / Path(source.archive_member).name
            if output_path in expected_output_paths:
                raise ValueError(f"Duplicate output filename: {output_path.name}")
            expected_output_paths.add(output_path)
            _atomic_write_bytes(output_path, text_bytes)

            title = first_non_empty_line(text)
            if not title:
                raise ValueError(
                    f"{source.archive_path}:{source.archive_member}: empty document title"
                )
            records.append(
                EnterpriseManifestRecord(
                    doc_id=source.doc_id,
                    title=title,
                    source_type=source.source_type,
                    source_path=relative_posix_path(output_path, project_root),
                    content_hash=hashlib.sha256(text_bytes).hexdigest(),
                    metadata={
                        "archive_id": source.archive_path.name,
                        "source_archive_member": source.archive_member,
                    },
                )
            )

    actual_output_paths = set(raw_output_dir.glob("*.txt"))
    unexpected_paths = sorted(actual_output_paths - expected_output_paths)
    if unexpected_paths:
        raise ValueError(
            "Raw output directory contains unexpected .txt files: "
            f"{[path.name for path in unexpected_paths[:10]]}"
        )

    manifest_bytes = b"".join(
        (
            json.dumps(
                record.to_jsonable(),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for record in records
    )
    _atomic_write_bytes(manifest_output_path, manifest_bytes)
    return records


def first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def relative_posix_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _read_zip_member(archive_path: Path, member: str) -> bytes:
    with zipfile.ZipFile(archive_path) as zf:
        return zf.read(member)


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".part",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
