"""Chunk local raw text documents into retrievable JSONL records."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
DEFAULT_SPLITTER_NAME = "langchain_recursive_character"
TITLE_HANDLING_PRESERVE = "preserve"
TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE = "exclude_first_non_empty_line"
VALID_TITLE_HANDLING = {
    TITLE_HANDLING_PRESERVE,
    TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE,
}


@dataclass(frozen=True)
class ChunkingConfig:
    """Parameters for recursive character chunking."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    separators: tuple[str, ...] = tuple(DEFAULT_SEPARATORS)
    title_handling: str = TITLE_HANDLING_PRESERVE
    include_config_metadata: bool = True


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
    chunk_content_hash: str
    source_start_char: int
    source_end_char: int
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
            "chunk_content_hash": self.chunk_content_hash,
            "source_start_char": self.source_start_char,
            "source_end_char": self.source_end_char,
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
    if effective_config.title_handling not in VALID_TITLE_HANDLING:
        raise ValueError(
            f"Unsupported title_handling: {effective_config.title_handling}"
        )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_config.chunk_size,
        chunk_overlap=effective_config.chunk_overlap,
        separators=list(effective_config.separators),
        length_function=len,
        add_start_index=True,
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

    source_bytes = full_source_path.read_bytes()
    actual_content_hash = hashlib.sha256(source_bytes).hexdigest()
    expected_content_hash = str(manifest["content_hash"])
    if actual_content_hash != expected_content_hash:
        raise ValueError(
            f"Manifest content_hash mismatch for {source_path}: "
            f"expected {expected_content_hash}, found {actual_content_hash}"
        )
    try:
        source_text = source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Source document is not valid UTF-8: {source_path}") from exc

    split_input, input_start_char = chunking_input(
        source_text,
        title_handling=config.title_handling,
    )
    documents = splitter.create_documents([split_input])
    if not documents and split_input.strip():
        raise ValueError(f"No chunks produced for non-empty source: {source_path}")

    base_metadata = dict(manifest.get("metadata") or {})
    if config.include_config_metadata:
        base_metadata |= {
            "splitter": DEFAULT_SPLITTER_NAME,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "separators": list(config.separators),
            "title_handling": config.title_handling,
        }
    records: list[DocumentChunk] = []
    for index, document in enumerate(documents):
        chunk_text = document.page_content
        relative_start = document.metadata.get("start_index")
        if not isinstance(relative_start, int) or relative_start < 0:
            raise ValueError(
                f"Invalid chunk start index for {source_path} chunk {index}: "
                f"{relative_start!r}"
            )
        start_char = input_start_char + relative_start
        end_char = start_char + len(chunk_text)
        if source_text[start_char:end_char] != chunk_text:
            raise ValueError(
                f"Chunk offset mismatch for {source_path} chunk {index}"
            )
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
                content_hash=expected_content_hash,
                chunk_content_hash=hashlib.sha256(
                    chunk_text.encode("utf-8")
                ).hexdigest(),
                source_start_char=start_char,
                source_end_char=end_char,
                metadata=base_metadata,
            )
        )
    return records


def chunking_input(source_text: str, *, title_handling: str) -> tuple[str, int]:
    """Return splitter input and its absolute starting offset in the source."""
    if title_handling == TITLE_HANDLING_PRESERVE:
        return source_text, 0
    if title_handling != TITLE_HANDLING_EXCLUDE_FIRST_NON_EMPTY_LINE:
        raise ValueError(f"Unsupported title_handling: {title_handling}")

    offset = 0
    for line in source_text.splitlines(keepends=True):
        offset += len(line)
        if line.strip():
            body = source_text[offset:]
            if not body.strip():
                raise ValueError("Source document has no body after title exclusion")
            return body, offset
    raise ValueError("Source document has no non-empty title line")


def write_chunks_jsonl(chunks: Iterable[DocumentChunk], path: Path) -> Path:
    """Atomically write deterministic compact chunk JSONL."""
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
            for chunk in chunks:
                temporary.write(
                    (
                        json.dumps(
                            chunk.to_jsonable(),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode("utf-8")
                )
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path
