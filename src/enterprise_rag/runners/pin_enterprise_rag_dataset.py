"""Pin EnterpriseRAG release assets and materialize the formal core questions."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from enterprise_rag.corpus.enterprise_rag import SourceArchive, scan_zip_sources
from enterprise_rag.corpus.release import (
    ReleaseAsset,
    ensure_release_asset,
    load_jsonl,
    select_core_questions,
    sha256_file,
)
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/enterprise_rag_release_v1.json"


def pin_enterprise_rag_dataset(config_path: Path) -> tuple[Path, Path]:
    """Verify release assets and write deterministic core question artifacts."""
    config = _load_config(config_path)
    assets = [_release_asset(row) for row in config["assets"]]
    for asset in assets:
        ensure_release_asset(asset)

    question_asset = _single_asset(assets, kind="questions")
    archive_assets = [asset for asset in assets if asset.kind == "confluence_archive"]
    selection = config["core_question_selection"]
    questions = load_jsonl(question_asset.path)
    selected = select_core_questions(
        questions,
        source_types=list(selection["source_types"]),
        gold_doc_count=int(selection["gold_doc_count"]),
        allowed_question_types=set(selection["allowed_question_types"]),
        expected_question_count=int(selection["expected_question_count"]),
        expected_type_counts={
            str(key): int(value)
            for key, value in selection["expected_type_counts"].items()
        },
    )

    sources = scan_zip_sources(
        [SourceArchive(asset.path, asset.url) for asset in archive_assets],
        source_type="confluence",
    )
    gold_doc_ids = [
        str(row["expected_doc_ids"][0])
        for row in selected
    ]
    missing_gold_doc_ids = sorted(set(gold_doc_ids) - set(sources))
    if missing_gold_doc_ids:
        raise ValueError(
            "Core expected documents are missing from Confluence archives: "
            f"{missing_gold_doc_ids}"
        )

    output_path = resolve_path(selection["output_path"])
    output_bytes = b"".join(
        (
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for row in selected
    )
    _atomic_write_bytes(output_path, output_bytes)

    type_counts: dict[str, int] = {}
    for row in selected:
        question_type = str(row["question_type"])
        type_counts[question_type] = type_counts.get(question_type, 0) + 1
    summary = {
        "schema_version": "enterprise_rag_core_question_summary_v1",
        "dataset": config["dataset"],
        "release_tag": config["release_tag"],
        "tag_commit": config["tag_commit"],
        "config_path": _display_path(config_path),
        "config_sha256": sha256_file(config_path),
        "assets": [
            {
                "name": asset.name,
                "kind": asset.kind,
                "url": asset.url,
                "path": _display_path(asset.path),
                "size_bytes": asset.size_bytes,
                "sha256": asset.sha256,
                **(
                    {"document_count": asset.expected_document_count}
                    if asset.expected_document_count is not None
                    else {}
                ),
                **(
                    {"record_count": asset.expected_record_count}
                    if asset.expected_record_count is not None
                    else {}
                ),
            }
            for asset in assets
        ],
        "selection": {
            "source_types": selection["source_types"],
            "gold_doc_count": selection["gold_doc_count"],
            "allowed_question_types": selection["allowed_question_types"],
        },
        "question_count": len(selected),
        "question_type_counts": type_counts,
        "question_ids": [str(row["question_id"]) for row in selected],
        "gold_doc_ids": gold_doc_ids,
        "unique_gold_doc_count": len(set(gold_doc_ids)),
        "source_question_count": len(questions),
        "excluded_question_count": len(questions) - len(selected),
        "output_path": _display_path(output_path),
        "output_sha256": sha256_file(output_path),
    }
    summary_path = resolve_path(selection["summary_output_path"])
    _atomic_write_bytes(
        summary_path,
        (
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
    )
    return output_path, summary_path


def _release_asset(row: dict[str, Any]) -> ReleaseAsset:
    return ReleaseAsset(
        name=str(row["name"]),
        kind=str(row["kind"]),
        url=str(row["url"]),
        path=resolve_path(row["path"]),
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


def _single_asset(assets: list[ReleaseAsset], *, kind: str) -> ReleaseAsset:
    matches = [asset for asset in assets if asset.kind == kind]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {kind} asset, found {len(matches)}")
    return matches[0]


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


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify EnterpriseRAG v1.0.0 and select formal core questions."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    output_path, summary_path = pin_enterprise_rag_dataset(
        resolve_path(args.config)
    )
    print(
        json.dumps(
            {
                "core_questions_path": str(output_path),
                "summary_path": str(summary_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
