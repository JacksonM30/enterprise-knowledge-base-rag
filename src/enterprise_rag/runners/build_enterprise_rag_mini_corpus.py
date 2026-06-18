"""Build a question-centered EnterpriseRAG-Bench mini corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from enterprise_rag.corpus.enterprise_rag import (
    SourceArchive,
    build_mini_corpus_manifest,
    ensure_source_archives,
    expected_doc_ids_by_question,
    load_selected_questions,
    scan_zip_sources,
    select_mini_corpus_sources,
)
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


def build_enterprise_rag_mini_corpus(config_path: Path) -> Path:
    """Build raw local text files and a manifest from a mini corpus config."""
    config = _load_config(config_path)
    archives = [
        SourceArchive(
            path=resolve_path(item["path"]),
            url=item.get("url"),
        )
        for item in config["source_archives"]
    ]
    ensured_archives = ensure_source_archives(archives)
    questions = load_selected_questions(resolve_path(config["question_selection_path"]))
    gold_doc_ids_by_question = expected_doc_ids_by_question(questions)
    sources_by_doc_id = scan_zip_sources(
        ensured_archives,
        source_type=config["source_type"],
    )
    selected_sources = select_mini_corpus_sources(
        sources_by_doc_id=sources_by_doc_id,
        gold_doc_ids_by_question=gold_doc_ids_by_question,
        distractor_count=int(config["distractor_count"]),
    )
    manifest_path = resolve_path(config["manifest_output_path"])
    records = build_mini_corpus_manifest(
        selected_sources=selected_sources,
        raw_output_dir=resolve_path(config["raw_output_dir"]),
        manifest_output_path=manifest_path,
        project_root=PROJECT_ROOT,
        corpus_name=config["corpus_name"],
    )
    role_counts: dict[str, int] = {}
    for record in records:
        role = str(record.metadata["role"])
        role_counts[role] = role_counts.get(role, 0) + 1
    print(
        json.dumps(
            {
                "manifest_output_path": str(manifest_path),
                "document_count": len(records),
                "role_counts": role_counts,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return manifest_path


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a question-centered EnterpriseRAG mini corpus."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/enterprise_rag_mini_corpus_v0.json",
    )
    args = parser.parse_args()
    build_enterprise_rag_mini_corpus(args.config)


if __name__ == "__main__":
    _main()
