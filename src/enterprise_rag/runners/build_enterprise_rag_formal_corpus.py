"""Build the full EnterpriseRAG-Bench Confluence manifest."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from enterprise_rag.corpus.enterprise_rag import (
    SourceArchive,
    build_formal_corpus_manifest,
    scan_zip_sources,
)
from enterprise_rag.corpus.release import (
    ReleaseAsset,
    ensure_release_asset,
    load_jsonl,
    sha256_file,
)
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/enterprise_rag_release_v1.json"


def build_enterprise_rag_formal_corpus(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    """Verify pinned inputs and build the full deterministic corpus manifest."""
    config = _load_config(config_path)
    corpus_config = config["formal_corpus"]
    assets = [
        _release_asset(row, project_root=project_root)
        for row in config["assets"]
    ]
    archive_assets = [
        asset for asset in assets if asset.kind == "confluence_archive"
    ]
    if not archive_assets:
        raise ValueError("No confluence_archive assets configured")
    for asset in archive_assets:
        ensure_release_asset(asset)

    sources = scan_zip_sources(
        [SourceArchive(asset.path, asset.url) for asset in archive_assets],
        source_type=str(corpus_config["source_type"]),
    )
    expected_document_count = int(corpus_config["expected_document_count"])
    manifest_path = _resolve_path(
        corpus_config["manifest_output_path"],
        project_root=project_root,
    )
    records = build_formal_corpus_manifest(
        sources_by_doc_id=sources,
        raw_output_dir=_resolve_path(
            corpus_config["raw_output_dir"],
            project_root=project_root,
        ),
        manifest_output_path=manifest_path,
        project_root=project_root,
        expected_document_count=expected_document_count,
    )

    core_questions_path = _resolve_path(
        config["core_question_selection"]["output_path"],
        project_root=project_root,
    )
    core_questions = load_jsonl(core_questions_path)
    gold_doc_ids = sorted(
        {
            str(doc_id)
            for row in core_questions
            for doc_id in row.get("expected_doc_ids") or []
        }
    )
    manifest_doc_ids = {record.doc_id for record in records}
    missing_gold_doc_ids = sorted(set(gold_doc_ids) - manifest_doc_ids)
    if missing_gold_doc_ids:
        raise ValueError(
            "Core expected documents are missing from formal manifest: "
            f"{missing_gold_doc_ids}"
        )

    archive_document_counts: dict[str, int] = {}
    for record in records:
        archive_id = str(record.metadata["archive_id"])
        archive_document_counts[archive_id] = (
            archive_document_counts.get(archive_id, 0) + 1
        )
    archives = {
        asset.name: {
            "path": _display_path(asset.path, project_root=project_root),
            "url": asset.url,
            "size_bytes": asset.size_bytes,
            "sha256": asset.sha256,
            "document_count": archive_document_counts.get(asset.name, 0),
        }
        for asset in sorted(archive_assets, key=lambda item: item.name)
    }
    summary = {
        "schema_version": "enterprise_rag_manifest_summary_v1",
        "dataset": config["dataset"],
        "release_tag": config["release_tag"],
        "tag_commit": config["tag_commit"],
        "corpus_name": corpus_config["corpus_name"],
        "corpus_version": corpus_config["corpus_version"],
        "config_path": _display_path(config_path, project_root=project_root),
        "config_sha256": sha256_file(config_path),
        "manifest_path": _display_path(
            manifest_path,
            project_root=project_root,
        ),
        "manifest_sha256": sha256_file(manifest_path),
        "raw_output_dir": corpus_config["raw_output_dir"],
        "document_count": len(records),
        "unique_doc_id_count": len(manifest_doc_ids),
        "archives": archives,
        "core_gold_doc_count": len(gold_doc_ids),
        "missing_core_gold_doc_ids": missing_gold_doc_ids,
    }
    summary_path = _resolve_path(
        corpus_config["summary_output_path"],
        project_root=project_root,
    )
    _atomic_write_json(summary_path, summary)
    return manifest_path, summary_path


def _release_asset(
    row: dict[str, Any],
    *,
    project_root: Path,
) -> ReleaseAsset:
    return ReleaseAsset(
        name=str(row["name"]),
        kind=str(row["kind"]),
        url=str(row["url"]),
        path=_resolve_path(row["path"], project_root=project_root),
        size_bytes=int(row["size_bytes"]),
        sha256=str(row["sha256"]),
        expected_document_count=(
            int(row["expected_document_count"])
            if row.get("expected_document_count") is not None
            else None
        ),
        expected_record_count=(
            int(row["expected_record_count"])
            if row.get("expected_record_count") is not None
            else None
        ),
    )


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def _resolve_path(path: str | Path, *, project_root: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root / candidate


def _display_path(path: Path, *, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the full EnterpriseRAG Confluence corpus manifest."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    manifest_path, summary_path = build_enterprise_rag_formal_corpus(
        resolve_path(args.config)
    )
    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "summary_path": str(summary_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
