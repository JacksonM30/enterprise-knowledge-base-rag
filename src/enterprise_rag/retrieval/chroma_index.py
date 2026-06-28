"""Minimal manifest lifecycle for local Chroma indexes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from enterprise_rag.corpus.release import sha256_file
from enterprise_rag.retrieval.chroma import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_CHROMA_INSERT_BATCH_SIZE,
    DEFAULT_CHROMA_TOP_K,
    ChromaDenseRetriever,
)
from enterprise_rag.retrieval.chunk_store import ChunkStore
from enterprise_rag.retrieval.embedding_inputs import TITLE_CHUNK_TEXT_V1


CHROMA_INDEX_SCHEMA_VERSION = "enterprise_rag_chroma_index_v1"
CHROMA_MANIFEST_FILENAME = "manifest.json"
CHROMA_DIRECTORY_NAME = "chroma"


def build_chroma_index(
    *,
    chunks_path: Path,
    index_dir: Path,
    embedding_model: Embeddings,
    embedding_model_name: str,
    embedding_dimensions: int,
    embedding_template: str = TITLE_CHUNK_TEXT_V1,
    collection_name: str = DEFAULT_CHROMA_COLLECTION,
    top_k: int = DEFAULT_CHROMA_TOP_K,
    insert_batch_size: int = DEFAULT_CHROMA_INSERT_BATCH_SIZE,
) -> ChromaDenseRetriever:
    """Build a complete local Chroma index and write its manifest last."""
    if index_dir.exists():
        raise FileExistsError(f"Chroma index directory already exists: {index_dir}")

    chunk_store = ChunkStore.from_jsonl(chunks_path)
    manifest = _manifest_for(
        chunks_path=chunks_path,
        chunk_store=chunk_store,
        embedding_model_name=embedding_model_name,
        embedding_dimensions=embedding_dimensions,
        embedding_template=embedding_template,
    )

    index_dir.mkdir(parents=True)
    retriever = ChromaDenseRetriever.build(
        chunk_store=chunk_store,
        embedding_model=embedding_model,
        persist_directory=index_dir / CHROMA_DIRECTORY_NAME,
        collection_name=collection_name,
        template_id=embedding_template,
        top_k=top_k,
        insert_batch_size=insert_batch_size,
    )
    _validate_chroma_ids(retriever, chunk_store)
    _write_manifest_atomic(index_dir / CHROMA_MANIFEST_FILENAME, manifest)
    return retriever


def load_chroma_index(
    *,
    chunks_path: Path,
    index_dir: Path,
    embedding_model: Embeddings,
    embedding_model_name: str,
    embedding_dimensions: int,
    embedding_template: str = TITLE_CHUNK_TEXT_V1,
    collection_name: str = DEFAULT_CHROMA_COLLECTION,
    top_k: int = DEFAULT_CHROMA_TOP_K,
) -> ChromaDenseRetriever:
    """Load a complete local Chroma index after validating its manifest."""
    manifest = read_chroma_manifest(index_dir / CHROMA_MANIFEST_FILENAME)
    chunk_store = ChunkStore.from_jsonl(chunks_path)
    expected_manifest = _manifest_for(
        chunks_path=chunks_path,
        chunk_store=chunk_store,
        embedding_model_name=embedding_model_name,
        embedding_dimensions=embedding_dimensions,
        embedding_template=embedding_template,
    )
    _validate_manifest(manifest, expected_manifest)
    retriever = ChromaDenseRetriever.load(
        chunk_store=chunk_store,
        embedding_model=embedding_model,
        persist_directory=index_dir / CHROMA_DIRECTORY_NAME,
        collection_name=collection_name,
        top_k=top_k,
    )
    _validate_chroma_ids(retriever, chunk_store)
    return retriever


def read_chroma_manifest(path: Path) -> dict[str, Any]:
    """Read and minimally validate a Chroma index manifest."""
    if not path.exists():
        raise FileNotFoundError(f"Chroma manifest does not exist: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid Chroma manifest JSON: {path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Chroma manifest must be a JSON object")
    if manifest.get("schema_version") != CHROMA_INDEX_SCHEMA_VERSION:
        raise ValueError("Chroma manifest schema_version mismatch")
    return manifest


def _manifest_for(
    *,
    chunks_path: Path,
    chunk_store: ChunkStore,
    embedding_model_name: str,
    embedding_dimensions: int,
    embedding_template: str,
) -> dict[str, Any]:
    return {
        "schema_version": CHROMA_INDEX_SCHEMA_VERSION,
        "chunks_sha256": sha256_file(chunks_path),
        "chunk_count": len(chunk_store),
        "embedding_model": embedding_model_name,
        "embedding_dimensions": embedding_dimensions,
        "embedding_template": embedding_template,
    }


def _validate_manifest(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    for key, expected_value in expected.items():
        if actual.get(key) != expected_value:
            raise ValueError(
                f"Chroma manifest {key} mismatch: "
                f"expected {expected_value!r}, found {actual.get(key)!r}"
            )


def _validate_chroma_ids(
    retriever: ChromaDenseRetriever,
    chunk_store: ChunkStore,
) -> None:
    chroma_ids = retriever.ids()
    chunk_ids = chunk_store.ids()
    if retriever.count() != len(chunk_store):
        raise ValueError(
            f"Chroma record count mismatch: expected {len(chunk_store)}, "
            f"found {retriever.count()}"
        )
    if chroma_ids != chunk_ids:
        missing = sorted(chunk_ids - chroma_ids)
        extra = sorted(chroma_ids - chunk_ids)
        raise ValueError(
            "Chroma ID set mismatch: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )


def _write_manifest_atomic(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as handle:
        handle.write(payload)
        temp_path = Path(handle.name)
    os.replace(temp_path, path)
