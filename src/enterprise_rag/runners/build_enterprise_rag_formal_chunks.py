"""Build and audit formal EnterpriseRAG Confluence chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from enterprise_rag.corpus.chunking import (
    DEFAULT_SPLITTER_NAME,
    TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE,
    ChunkingConfig,
    DocumentChunk,
    build_chunks_from_manifest,
    chunking_input,
    load_manifest,
    write_chunks_jsonl,
)
from enterprise_rag.corpus.release import load_jsonl, sha256_file
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/enterprise_rag_chunking_v1.json"


def build_enterprise_rag_formal_chunks(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path, Path]:
    """Build deterministic chunks, a machine audit, and a review sample."""
    config = _load_json(config_path)
    manifest_path = _resolve_path(config["manifest_path"], project_root)
    manifest_summary_path = _resolve_path(
        config["manifest_summary_path"],
        project_root,
    )
    manifest_summary = _load_json(manifest_summary_path)
    _validate_manifest_inputs(
        config=config,
        manifest_path=manifest_path,
        manifest_summary=manifest_summary,
    )

    manifest_records = load_manifest(manifest_path)
    splitter_config = config["splitter"]
    if str(splitter_config["name"]) != DEFAULT_SPLITTER_NAME:
        raise ValueError(
            "Formal splitter name does not match the implemented splitter"
        )
    chunking_config = ChunkingConfig(
        chunk_size=int(splitter_config["chunk_size"]),
        chunk_overlap=int(splitter_config["chunk_overlap"]),
        separators=tuple(str(item) for item in splitter_config["separators"]),
        title_handling=str(splitter_config["title_handling"]),
        include_config_metadata=False,
    )
    if (
        chunking_config.title_handling
        != TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE
    ):
        raise ValueError(
            "Formal chunking must exclude the first non-empty title line"
        )
    chunks = build_chunks_from_manifest(
        manifest_records,
        project_root=project_root,
        config=chunking_config,
    )

    chunks_path = _resolve_path(config["chunks_output_path"], project_root)
    write_chunks_jsonl(chunks, chunks_path)

    core_questions = load_jsonl(
        _resolve_path(config["core_questions_path"], project_root)
    )
    core_gold_doc_ids = sorted(
        {
            str(doc_id)
            for row in core_questions
            for doc_id in row.get("expected_doc_ids") or []
        }
    )
    audit_path = _resolve_path(config["audit_output_path"], project_root)
    audit = build_audit_sample(
        chunks,
        manifest_records=manifest_records,
        core_gold_doc_ids=core_gold_doc_ids,
        project_root=project_root,
        total_document_count=int(
            config["audit_sample"]["total_document_count"]
        ),
        core_gold_document_count=int(
            config["audit_sample"]["core_gold_document_count"]
        ),
        context_chars=int(config["audit_sample"]["context_chars"]),
    )
    _atomic_write_json(audit_path, audit)

    summary = build_chunk_summary(
        chunks,
        manifest_records=manifest_records,
        manifest_summary=manifest_summary,
        config=config,
        config_path=config_path,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
        audit_path=audit_path,
        project_root=project_root,
    )
    _validate_chunk_summary(summary)
    summary_path = _resolve_path(config["summary_output_path"], project_root)
    _atomic_write_json(summary_path, summary)
    return chunks_path, summary_path, audit_path


def build_chunk_summary(
    chunks: list[DocumentChunk],
    *,
    manifest_records: list[dict[str, Any]],
    manifest_summary: dict[str, Any],
    config: dict[str, Any],
    config_path: Path,
    manifest_path: Path,
    chunks_path: Path,
    audit_path: Path,
    project_root: Path,
) -> dict[str, Any]:
    """Return deterministic integrity and distribution statistics."""
    chunks_by_doc_id: dict[str, list[DocumentChunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_doc_id[chunk.doc_id].append(chunk)
    manifest_by_doc_id = {
        str(record["doc_id"]): record for record in manifest_records
    }
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    chunk_hash_counts = Counter(chunk.chunk_content_hash for chunk in chunks)
    lengths = [chunk.char_count for chunk in chunks]

    empty_chunks = [chunk.chunk_id for chunk in chunks if not chunk.text.strip()]
    title_only_chunks: list[str] = []
    offset_mismatches: list[str] = []
    document_hash_mismatches: list[str] = []
    chunk_hash_mismatches: list[str] = []
    for doc_id, document_chunks in chunks_by_doc_id.items():
        record = manifest_by_doc_id[doc_id]
        source_bytes = (project_root / str(record["source_path"])).read_bytes()
        source_text = source_bytes.decode("utf-8")
        _, body_start_char = chunking_input(
            source_text,
            title_handling=TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE,
        )
        if hashlib.sha256(source_bytes).hexdigest() != str(
            record["content_hash"]
        ):
            document_hash_mismatches.append(doc_id)
        for chunk in document_chunks:
            if chunk.source_end_char <= body_start_char:
                title_only_chunks.append(chunk.chunk_id)
            if (
                source_text[chunk.source_start_char:chunk.source_end_char]
                != chunk.text
            ):
                offset_mismatches.append(chunk.chunk_id)
            if hashlib.sha256(chunk.text.encode("utf-8")).hexdigest() != (
                chunk.chunk_content_hash
            ):
                chunk_hash_mismatches.append(chunk.chunk_id)

    manifest_doc_ids = set(manifest_by_doc_id)
    chunked_doc_ids = set(chunks_by_doc_id)
    return {
        "schema_version": "enterprise_rag_chunk_summary_v1",
        "corpus_name": manifest_summary["corpus_name"],
        "corpus_version": config["corpus_version"],
        "chunker_version": config["chunker_version"],
        "config_path": _display_path(config_path, project_root),
        "config_sha256": sha256_file(config_path),
        "manifest_path": _display_path(manifest_path, project_root),
        "manifest_sha256": sha256_file(manifest_path),
        "chunks_path": _display_path(chunks_path, project_root),
        "chunks_sha256": sha256_file(chunks_path),
        "audit_path": _display_path(audit_path, project_root),
        "audit_sha256": sha256_file(audit_path),
        "splitter": config["splitter"],
        "document_count": len(manifest_records),
        "chunked_document_count": len(chunked_doc_ids),
        "chunk_count": len(chunks),
        "unique_chunk_id_count": len(set(chunk_ids)),
        "length_chars": _length_statistics(lengths),
        "chunks_below_100_chars": sum(length < 100 for length in lengths),
        "chunks_below_200_chars": sum(length < 200 for length in lengths),
        "duplicate_chunk_content_hash_count": sum(
            count - 1 for count in chunk_hash_counts.values() if count > 1
        ),
        "integrity": {
            "empty_chunk_count": len(empty_chunks),
            "title_only_chunk_count": len(title_only_chunks),
            "missing_document_chunk_count": len(
                manifest_doc_ids - chunked_doc_ids
            ),
            "duplicate_chunk_id_count": len(chunk_ids) - len(set(chunk_ids)),
            "offset_mismatch_count": len(offset_mismatches),
            "document_hash_mismatch_count": len(document_hash_mismatches),
            "chunk_hash_mismatch_count": len(chunk_hash_mismatches),
        },
    }


def build_audit_sample(
    chunks: list[DocumentChunk],
    *,
    manifest_records: list[dict[str, Any]],
    core_gold_doc_ids: list[str],
    project_root: Path,
    total_document_count: int,
    core_gold_document_count: int,
    context_chars: int,
) -> dict[str, Any]:
    """Select deterministic length-stratified documents for human review."""
    if total_document_count <= 0:
        raise ValueError("audit total_document_count must be positive")
    if not 0 <= core_gold_document_count <= total_document_count:
        raise ValueError("invalid core_gold_document_count")

    chunks_by_doc_id: dict[str, list[DocumentChunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_doc_id[chunk.doc_id].append(chunk)
    source_lengths = {
        str(record["doc_id"]): (
            project_root / str(record["source_path"])
        ).stat().st_size
        for record in manifest_records
    }
    selected_gold = [
        doc_id
        for doc_id in core_gold_doc_ids
        if doc_id in chunks_by_doc_id
    ][:core_gold_document_count]
    remaining_count = total_document_count - len(selected_gold)
    ordered = sorted(
        (
            (source_lengths[doc_id], doc_id)
            for doc_id in chunks_by_doc_id
            if doc_id not in selected_gold
        ),
        key=lambda item: (item[0], item[1]),
    )
    stratified_ids = _evenly_spaced_ids(ordered, remaining_count)
    selected_ids = selected_gold + stratified_ids

    samples = []
    for doc_id in selected_ids:
        document_chunks = chunks_by_doc_id[doc_id]
        indexes = sorted(
            {0, len(document_chunks) // 2, len(document_chunks) - 1}
        )
        source_text = (
            project_root / document_chunks[0].source_path
        ).read_bytes().decode("utf-8")
        chunk_samples = []
        for index in indexes:
            chunk = document_chunks[index]
            chunk_samples.append(
                {
                    "position": (
                        "first"
                        if index == 0
                        else "last"
                        if index == len(document_chunks) - 1
                        else "middle"
                    ),
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "source_start_char": chunk.source_start_char,
                    "source_end_char": chunk.source_end_char,
                    "context_before": source_text[
                        max(0, chunk.source_start_char - context_chars):
                        chunk.source_start_char
                    ],
                    "text": chunk.text,
                    "context_after": source_text[
                        chunk.source_end_char:
                        chunk.source_end_char + context_chars
                    ],
                }
            )
        samples.append(
            {
                "doc_id": doc_id,
                "title": document_chunks[0].title,
                "source_path": document_chunks[0].source_path,
                "source_char_count": len(source_text),
                "chunk_count": len(document_chunks),
                "selection_group": (
                    "core_gold" if doc_id in selected_gold else "length_stratified"
                ),
                "chunks": chunk_samples,
            }
        )
    return {
        "schema_version": "enterprise_rag_chunk_audit_sample_v1",
        "selection": {
            "total_document_count": len(selected_ids),
            "core_gold_document_count": len(selected_gold),
            "length_stratified_document_count": len(stratified_ids),
            "context_chars": context_chars,
        },
        "documents": samples,
    }


def _validate_manifest_inputs(
    *,
    config: dict[str, Any],
    manifest_path: Path,
    manifest_summary: dict[str, Any],
) -> None:
    if config["corpus_version"] != manifest_summary["corpus_version"]:
        raise ValueError("Chunking corpus_version does not match manifest summary")
    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash != manifest_summary["manifest_sha256"]:
        raise ValueError(
            "Manifest SHA256 does not match manifest summary: "
            f"{actual_manifest_hash}"
        )


def _validate_chunk_summary(summary: dict[str, Any]) -> None:
    critical_fields = (
        "empty_chunk_count",
        "title_only_chunk_count",
        "missing_document_chunk_count",
        "duplicate_chunk_id_count",
        "offset_mismatch_count",
        "document_hash_mismatch_count",
        "chunk_hash_mismatch_count",
    )
    failures = {
        field: int(summary["integrity"][field])
        for field in critical_fields
        if int(summary["integrity"][field]) != 0
    }
    if failures:
        raise ValueError(f"Formal chunk integrity validation failed: {failures}")
    if int(summary["length_chars"]["max"]) > int(
        summary["splitter"]["chunk_size"]
    ):
        raise ValueError("Formal chunk exceeds configured chunk_size")


def _length_statistics(values: list[int]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot summarize empty chunk lengths")
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p10": _nearest_rank_percentile(ordered, 0.10),
        "p50": _nearest_rank_percentile(ordered, 0.50),
        "p90": _nearest_rank_percentile(ordered, 0.90),
        "p95": _nearest_rank_percentile(ordered, 0.95),
        "max": ordered[-1],
        "mean": round(statistics.fmean(ordered), 2),
    }


def _nearest_rank_percentile(ordered: list[int], quantile: float) -> int:
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _evenly_spaced_ids(
    ordered: list[tuple[int, str]],
    count: int,
) -> list[str]:
    if count <= 0:
        return []
    if count > len(ordered):
        raise ValueError("Audit sample exceeds available documents")
    if count == 1:
        return [ordered[len(ordered) // 2][1]]
    indexes = [
        round(index * (len(ordered) - 1) / (count - 1))
        for index in range(count)
    ]
    return [ordered[index][1] for index in indexes]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    content = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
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


def _resolve_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root / candidate


def _display_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and audit formal EnterpriseRAG Confluence chunks."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    chunks_path, summary_path, audit_path = (
        build_enterprise_rag_formal_chunks(resolve_path(args.config))
    )
    print(
        json.dumps(
            {
                "chunks_path": str(chunks_path),
                "summary_path": str(summary_path),
                "audit_path": str(audit_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
