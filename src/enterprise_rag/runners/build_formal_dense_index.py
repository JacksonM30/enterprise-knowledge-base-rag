"""Build and smoke-test the formal persistent Dense index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from enterprise_rag.corpus.enterprise_rag import load_selected_questions
from enterprise_rag.model_clients.embeddings import get_embedding_model
from enterprise_rag.retrieval.chroma import (
    DEFAULT_CHROMA_INSERT_BATCH_SIZE,
    DEFAULT_CHROMA_TOP_K,
)
from enterprise_rag.retrieval.chroma_index import (
    build_chroma_index,
    load_chroma_index,
)
from enterprise_rag.retrieval.embedding_inputs import TITLE_CHUNK_TEXT_V1
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


DEFAULT_FORMAL_CHUNKS_PATH = (
    PROJECT_ROOT / "outputs/enterprise_rag/formal_v1/chunks.jsonl"
)
DEFAULT_FORMAL_QUESTIONS_PATH = (
    PROJECT_ROOT / "outputs/enterprise_rag/formal_v1/core_questions.jsonl"
)
DEFAULT_FORMAL_INDEX_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/indexes/formal_dense_text_embedding_v4_d1024_v1"
)
FORMAL_EMBEDDING_MODEL = "text-embedding-v4"
FORMAL_EMBEDDING_DIMENSIONS = 1024
FORMAL_EMBEDDING_BATCH_SIZE = 10
FORMAL_EMBEDDING_MAX_RETRIES = 3
FORMAL_EMBEDDING_TIMEOUT_SECONDS = 60.0
FORMAL_CHUNK_COUNT = 68_625
FORMAL_SMOKE_QUESTION_COUNT = 3


def build_formal_dense_index(
    *,
    chunks_path: Path = DEFAULT_FORMAL_CHUNKS_PATH,
    questions_path: Path = DEFAULT_FORMAL_QUESTIONS_PATH,
    index_dir: Path = DEFAULT_FORMAL_INDEX_DIR,
    expected_chunk_count: int = FORMAL_CHUNK_COUNT,
    smoke_question_count: int = FORMAL_SMOKE_QUESTION_COUNT,
    embedding_model: Embeddings | None = None,
) -> dict[str, Any]:
    """Build, reload, and smoke-test one fixed formal Dense index."""
    questions = _preflight(
        chunks_path=chunks_path,
        questions_path=questions_path,
        index_dir=index_dir,
        expected_chunk_count=expected_chunk_count,
        smoke_question_count=smoke_question_count,
    )
    model = embedding_model or get_embedding_model(
        provider="dashscope",
        model=FORMAL_EMBEDDING_MODEL,
        dimensions=FORMAL_EMBEDDING_DIMENSIONS,
        chunk_size=FORMAL_EMBEDDING_BATCH_SIZE,
        max_retries=FORMAL_EMBEDDING_MAX_RETRIES,
        timeout=FORMAL_EMBEDDING_TIMEOUT_SECONDS,
    )

    build_chroma_index(
        chunks_path=chunks_path,
        index_dir=index_dir,
        embedding_model=model,
        embedding_model_name=FORMAL_EMBEDDING_MODEL,
        embedding_dimensions=FORMAL_EMBEDDING_DIMENSIONS,
        embedding_template=TITLE_CHUNK_TEXT_V1,
        top_k=DEFAULT_CHROMA_TOP_K,
        insert_batch_size=DEFAULT_CHROMA_INSERT_BATCH_SIZE,
    )
    reloaded = load_chroma_index(
        chunks_path=chunks_path,
        index_dir=index_dir,
        embedding_model=model,
        embedding_model_name=FORMAL_EMBEDDING_MODEL,
        embedding_dimensions=FORMAL_EMBEDDING_DIMENSIONS,
        embedding_template=TITLE_CHUNK_TEXT_V1,
        top_k=DEFAULT_CHROMA_TOP_K,
    )

    smoke_results: list[dict[str, Any]] = []
    expected_result_count = min(DEFAULT_CHROMA_TOP_K, expected_chunk_count)
    for question in questions[:smoke_question_count]:
        results = reloaded.retrieve(
            str(question["question"]),
            top_k=DEFAULT_CHROMA_TOP_K,
        )
        if len(results) != expected_result_count:
            raise ValueError(
                "Dense smoke result count mismatch: "
                f"expected {expected_result_count}, found {len(results)}"
            )
        smoke_results.append(
            {
                "question_id": str(question["question_id"]),
                "result_count": len(results),
                "top_chunk_id": results[0].passage.id,
                "top_title": results[0].passage.title,
            }
        )

    return {
        "index_dir": _display_path(index_dir),
        "chunk_count": expected_chunk_count,
        "embedding_model": FORMAL_EMBEDDING_MODEL,
        "embedding_dimensions": FORMAL_EMBEDDING_DIMENSIONS,
        "embedding_template": TITLE_CHUNK_TEXT_V1,
        "chroma_insert_batch_size": DEFAULT_CHROMA_INSERT_BATCH_SIZE,
        "smoke_results": smoke_results,
    }


def _preflight(
    *,
    chunks_path: Path,
    questions_path: Path,
    index_dir: Path,
    expected_chunk_count: int,
    smoke_question_count: int,
) -> list[dict[str, Any]]:
    if expected_chunk_count <= 0:
        raise ValueError("expected_chunk_count must be positive")
    if smoke_question_count <= 0:
        raise ValueError("smoke_question_count must be positive")
    if index_dir.exists():
        raise FileExistsError(f"Chroma index directory already exists: {index_dir}")
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Formal chunks file does not exist: {chunks_path}")
    if not questions_path.is_file():
        raise FileNotFoundError(
            f"Formal questions file does not exist: {questions_path}"
        )

    actual_chunk_count = _count_jsonl_records(chunks_path)
    if actual_chunk_count != expected_chunk_count:
        raise ValueError(
            "Formal chunk count mismatch: "
            f"expected {expected_chunk_count}, found {actual_chunk_count}"
        )

    questions = load_selected_questions(questions_path)
    if len(questions) < smoke_question_count:
        raise ValueError(
            "Not enough formal questions for smoke test: "
            f"need {smoke_question_count}, found {len(questions)}"
        )
    for question in questions[:smoke_question_count]:
        if not str(question.get("question_id") or "").strip():
            raise ValueError("Smoke question is missing question_id")
        if not str(question.get("question") or "").strip():
            raise ValueError("Smoke question is missing question text")
    return questions


def _count_jsonl_records(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the formal persistent Dense index."
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_FORMAL_CHUNKS_PATH)
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_FORMAL_QUESTIONS_PATH,
    )
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_FORMAL_INDEX_DIR)
    args = parser.parse_args()
    summary = build_formal_dense_index(
        chunks_path=resolve_path(args.chunks),
        questions_path=resolve_path(args.questions),
        index_dir=resolve_path(args.index_dir),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
