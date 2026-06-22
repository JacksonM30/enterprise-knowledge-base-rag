"""Adapters from persisted enterprise chunks to retrieval passages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from enterprise_rag.retrieval.types import Passage


CHUNK_METADATA_FIELDS = (
    "doc_id",
    "source_type",
    "source_path",
    "title",
    "heading_path",
    "chunk_index",
    "char_count",
    "token_count",
    "content_hash",
    "chunk_content_hash",
    "source_start_char",
    "source_end_char",
)


def load_chunk_passages(path: Path) -> list[Passage]:
    """Load chunk JSONL records as retrieval passages."""
    passages: list[Passage] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
                passages.append(passage_from_chunk_record(record))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid chunk record: {exc}") from exc
    if not passages:
        raise ValueError(f"No chunk passages loaded from {path}")
    return passages


def passage_from_chunk_record(record: dict[str, Any]) -> Passage:
    """Convert one chunk record with Passage.id as the canonical chunk ID."""
    metadata = dict(record.get("metadata") or {})
    metadata.update(
        {
            field: record.get(field)
            for field in CHUNK_METADATA_FIELDS
        }
    )
    return Passage(
        id=str(record["chunk_id"]),
        text=str(record["text"]),
        title=str(record.get("title") or ""),
        metadata=metadata,
    )
