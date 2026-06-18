"""Chunk local raw text documents into retrievable JSONL records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
DEFAULT_SPLITTER_NAME = "langchain_recursive_character"


@dataclass(frozen=True)
class ChunkingConfig:
    """Parameters for recursive character chunking."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    separators: tuple[str, ...] = tuple(DEFAULT_SEPARATORS)


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable chunk with stable document metadata."""

    chunk_id: str
    doc_id: str
    source_type: str
    source_path: str
    title: str
    heading_path: list[str]
    chunk_index: int
    text: str
    char_count: int
    token_count: int | None
    content_hash: str
    metadata: dict[str, Any]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "title": self.title,
            "heading_path": self.heading_path,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "char_count": self.char_count,
            "token_count": self.token_count,
            "content_hash": self.content_hash,
            "metadata": self.metadata,
        }


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Load document manifest JSONL records."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    if not records:
        raise ValueError(f"No manifest records loaded from {path}")
    return records


def build_chunks_from_manifest(
    manifest_records: Iterable[dict[str, Any]],
    *,
    project_root: Path,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Read raw source files from manifest records and return chunk records."""
    effective_config = config or ChunkingConfig()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_config.chunk_size,
        chunk_overlap=effective_config.chunk_overlap,
        separators=list(effective_config.separators),
        length_function=len,
    )

    chunks: list[DocumentChunk] = []
    for manifest in manifest_records:
        chunks.extend(
            chunk_manifest_record(
                manifest,
                project_root=project_root,
                splitter=splitter,
                config=effective_config,
            )
        )
    if not chunks:
        raise ValueError("No chunks were produced from manifest records")
    return chunks


def chunk_manifest_record(
    manifest: dict[str, Any],
    *,
    project_root: Path,
    splitter: RecursiveCharacterTextSplitter,
    config: ChunkingConfig,
) -> list[DocumentChunk]:
    """Chunk one manifest record while preserving source metadata."""
    source_path = str(manifest["source_path"])
    full_source_path = project_root / source_path
    if not full_source_path.exists():
        raise FileNotFoundError(f"Manifest source_path does not exist: {source_path}")

    text = full_source_path.read_text(encoding="utf-8")
    split_texts = [chunk for chunk in splitter.split_text(text) if chunk.strip()]
    if not split_texts and text.strip():
        split_texts = [text]

    source_offsets = find_chunk_offsets(text, split_texts)
    base_metadata = dict(manifest.get("metadata") or {})
    records: list[DocumentChunk] = []
    for index, chunk_text in enumerate(split_texts):
        start_char, end_char = source_offsets[index]
        records.append(
            DocumentChunk(
                chunk_id=f"{manifest['doc_id']}::chunk_{index:04d}",
                doc_id=str(manifest["doc_id"]),
                source_type=str(manifest["source_type"]),
                source_path=source_path,
                title=str(manifest["title"]),
                heading_path=[],
                chunk_index=index,
                text=chunk_text,
                char_count=len(chunk_text),
                token_count=None,
                content_hash=str(manifest["content_hash"]),
                metadata=base_metadata
                | {
                    "splitter": DEFAULT_SPLITTER_NAME,
                    "chunk_size": config.chunk_size,
                    "chunk_overlap": config.chunk_overlap,
                    "separators": list(config.separators),
                    "source_start_char": start_char,
                    "source_end_char": end_char,
                },
            )
        )
    return records


def find_chunk_offsets(source_text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """Best-effort monotonic source offsets for possibly overlapping chunks."""
    offsets: list[tuple[int, int]] = []
    search_start = 0
    for chunk in chunks:
        start = source_text.find(chunk, search_start)
        if start == -1:
            start = source_text.find(chunk)
        if start == -1:
            start = search_start
        end = start + len(chunk)
        offsets.append((start, end))
        search_start = max(start + 1, end - min(50, len(chunk)))
    return offsets


def write_chunks_jsonl(chunks: Iterable[DocumentChunk], path: Path) -> Path:
    """Write chunk records as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_jsonable(), ensure_ascii=False) + "\n")
    return path
