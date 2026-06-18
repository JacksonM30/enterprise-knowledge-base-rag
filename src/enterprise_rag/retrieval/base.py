"""Shared retrieval types and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from enterprise_rag.retrieval.types import Passage


@dataclass(frozen=True)
class RetrievalResult:
    passage: Passage
    score: float | None
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    def retrieve(self, query: str, *, top_k: int | None = None) -> list[RetrievalResult]:
        """Return ranked retrieval results for a query."""


def passage_to_metadata(passage: Passage) -> dict[str, Any]:
    """Serialize a passage into LangChain document metadata."""
    return {
        "id": passage.id,
        "title": passage.title,
        "metadata": dict(passage.metadata),
    }


def passage_from_metadata(metadata: dict[str, Any], text: str) -> Passage:
    """Restore a passage from LangChain document metadata."""
    passage_metadata = metadata.get("metadata") or {}
    if not isinstance(passage_metadata, dict):
        raise ValueError("Passage metadata must be an object")
    return Passage(
        id=str(metadata["id"]),
        text=text,
        title=str(metadata.get("title") or ""),
        metadata=dict(passage_metadata),
    )
