"""Read-only lookup of authoritative passages by chunk ID."""

from __future__ import annotations

from pathlib import Path

from enterprise_rag.retrieval.passages import load_chunk_passages
from enterprise_rag.retrieval.types import Passage


class ChunkStore:
    """In-memory read-only Passage lookup loaded from chunks JSONL."""

    def __init__(self, passages: list[Passage]) -> None:
        if not passages:
            raise ValueError("ChunkStore requires at least one Passage")

        passages_by_id: dict[str, Passage] = {}
        for passage in passages:
            if passage.id in passages_by_id:
                raise ValueError(f"Duplicate chunk ID in ChunkStore: {passage.id}")
            passages_by_id[passage.id] = passage
        self._passages_by_id = passages_by_id

    @classmethod
    def from_jsonl(cls, path: Path) -> ChunkStore:
        """Load and validate a chunks JSONL artifact once."""
        return cls(load_chunk_passages(path))

    def get(self, chunk_id: str) -> Passage:
        """Return one authoritative Passage or fail on an unknown ID."""
        try:
            return self._passages_by_id[chunk_id]
        except KeyError as exc:
            raise KeyError(f"ChunkStore does not contain chunk ID: {chunk_id}") from exc

    def get_many(self, chunk_ids: list[str]) -> list[Passage]:
        """Return passages in the same order as the requested IDs."""
        return [self.get(chunk_id) for chunk_id in chunk_ids]

    def passages(self) -> tuple[Passage, ...]:
        """Return all passages in deterministic artifact order."""
        return tuple(self._passages_by_id.values())

    def ids(self) -> set[str]:
        """Return all known chunk IDs."""
        return set(self._passages_by_id)

    def __len__(self) -> int:
        return len(self._passages_by_id)
