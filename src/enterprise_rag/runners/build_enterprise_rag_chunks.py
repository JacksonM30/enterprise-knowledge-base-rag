"""Build EnterpriseRAG document chunks from the mini corpus manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterprise_rag.corpus.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEPARATORS,
    ChunkingConfig,
    build_chunks_from_manifest,
    load_manifest,
    write_chunks_jsonl,
)
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "outputs/enterprise_rag/mini_corpus_v0/manifest.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs/enterprise_rag/mini_corpus_v0/chunks.jsonl"


def build_enterprise_rag_chunks(
    *,
    manifest_path: Path,
    output_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Path:
    """Build chunks from a mini corpus manifest."""
    manifest_records = load_manifest(manifest_path)
    config = ChunkingConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=tuple(DEFAULT_SEPARATORS),
    )
    chunks = build_chunks_from_manifest(
        manifest_records,
        project_root=PROJECT_ROOT,
        config=config,
    )
    write_chunks_jsonl(chunks, output_path)
    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "output_path": str(output_path),
                "document_count": len(manifest_records),
                "chunk_count": len(chunks),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return output_path


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build EnterpriseRAG chunks from the mini corpus manifest."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    build_enterprise_rag_chunks(
        manifest_path=resolve_path(args.manifest),
        output_path=resolve_path(args.output),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )


if __name__ == "__main__":
    _main()
