"""Offline migration for retrieval artifacts with preserved rankings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from enterprise_rag.evaluation.retrieval import (
    aggregate_retrieval_records,
    document_retrieval_metrics,
)


SOURCE_SCHEMA_VERSION = "enterprise_retrieval_v0"
TARGET_SCHEMA_VERSION = "enterprise_retrieval_v1"


def migrate_retrieval_run(
    *,
    source_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Recalculate v1 metrics from a v0 run without rerunning retrieval."""
    source_results_path = source_dir / "results.jsonl"
    source_summary_path = source_dir / "summary.json"
    records = _load_jsonl(source_results_path)
    source_summary = _load_json(source_summary_path)
    _require_schema(source_summary, path=source_summary_path)

    migrated_records = [
        _migrate_record(record, path=source_results_path) for record in records
    ]
    aggregate = aggregate_retrieval_records(migrated_records)
    summary = _preserved_summary_metadata(source_summary) | aggregate
    summary["schema_version"] = TARGET_SCHEMA_VERSION
    summary["migrated_from_schema_version"] = SOURCE_SCHEMA_VERSION

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"
    with results_path.open("w", encoding="utf-8") as handle:
        for record in migrated_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results_path, summary_path


def _migrate_record(record: dict[str, Any], *, path: Path) -> dict[str, Any]:
    _require_schema(record, path=path)
    migrated = dict(record)
    migrated["schema_version"] = TARGET_SCHEMA_VERSION
    migrated["migrated_from_schema_version"] = SOURCE_SCHEMA_VERSION
    if record.get("error") is None:
        question = record["question"]
        migrated["metrics"] = document_retrieval_metrics(
            [str(doc_id) for doc_id in record["retrieved_doc_ids"]],
            [str(doc_id) for doc_id in question["expected_doc_ids"]],
        )
    return migrated


def _preserved_summary_metadata(summary: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "schema_version",
        "question_count",
        "successful_question_count",
        "error_count",
        "mrr",
        "query_latency_ms",
        "question_type_breakdown",
    }
    return {
        key: value
        for key, value in summary.items()
        if key not in excluded
        and not key.startswith("document_recall_at_")
        and not key.startswith("missed_question_ids_at_")
    }


def _require_schema(record: dict[str, Any], *, path: Path) -> None:
    schema_version = record.get("schema_version")
    if schema_version != SOURCE_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: expected {SOURCE_SCHEMA_VERSION}, found {schema_version!r}"
        )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    if not records:
        raise ValueError(f"{path}: no retrieval records")
    return records


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
