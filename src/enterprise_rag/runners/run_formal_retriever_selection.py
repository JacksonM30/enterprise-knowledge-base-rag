"""Run the fixed formal Dense and Hybrid retrieval comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.embeddings import Embeddings

from enterprise_rag.corpus.enterprise_rag import load_selected_questions
from enterprise_rag.evaluation.comparison import compare_retrieval_runs
from enterprise_rag.model_clients.embeddings import get_embedding_model
from enterprise_rag.retrieval.bm25 import BM25Retriever
from enterprise_rag.retrieval.chroma_index import load_chroma_index
from enterprise_rag.retrieval.chunk_store import ChunkStore
from enterprise_rag.retrieval.embedding_inputs import TITLE_CHUNK_TEXT_V1
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path
from enterprise_rag.runners.build_formal_dense_index import (
    DEFAULT_FORMAL_CHUNKS_PATH,
    DEFAULT_FORMAL_INDEX_DIR,
    DEFAULT_FORMAL_QUESTIONS_PATH,
    FORMAL_CHUNK_COUNT,
    FORMAL_EMBEDDING_DIMENSIONS,
    FORMAL_EMBEDDING_MAX_RETRIES,
    FORMAL_EMBEDDING_MODEL,
    FORMAL_EMBEDDING_TIMEOUT_SECONDS,
)
from enterprise_rag.runners.run_enterprise_retrieval import evaluate_retriever


DEFAULT_FORMAL_BM25_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/retrieval/formal_bm25_v1"
)
DEFAULT_FORMAL_DENSE_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/formal_dense_text_embedding_v4_d1024_v1"
)
DEFAULT_FORMAL_HYBRID_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/formal_hybrid_rrf_bm25_dense_v1"
)
FORMAL_QUESTION_COUNT = 36
FORMAL_TOP_K = 20
FORMAL_RECALL_KS = (1, 3, 5, 10, 20)
FORMAL_HYBRID_CANDIDATE_K = 20
FORMAL_HYBRID_WEIGHTS = (0.5, 0.5)
FORMAL_HYBRID_RRF_K = 60


def run_formal_retriever_selection(
    *,
    questions_path: Path = DEFAULT_FORMAL_QUESTIONS_PATH,
    chunks_path: Path = DEFAULT_FORMAL_CHUNKS_PATH,
    index_dir: Path = DEFAULT_FORMAL_INDEX_DIR,
    bm25_dir: Path = DEFAULT_FORMAL_BM25_DIR,
    dense_dir: Path = DEFAULT_FORMAL_DENSE_DIR,
    hybrid_dir: Path = DEFAULT_FORMAL_HYBRID_DIR,
    expected_question_count: int = FORMAL_QUESTION_COUNT,
    expected_chunk_count: int = FORMAL_CHUNK_COUNT,
    embedding_model: Embeddings | None = None,
) -> dict[str, Any]:
    """Evaluate formal Dense and Hybrid retrieval without rebuilding vectors."""
    questions, chunk_store = _preflight(
        questions_path=questions_path,
        chunks_path=chunks_path,
        index_dir=index_dir,
        bm25_dir=bm25_dir,
        dense_dir=dense_dir,
        hybrid_dir=hybrid_dir,
        expected_question_count=expected_question_count,
        expected_chunk_count=expected_chunk_count,
    )
    passages = chunk_store.passages()
    model = embedding_model or get_embedding_model(
        provider="dashscope",
        model=FORMAL_EMBEDDING_MODEL,
        dimensions=FORMAL_EMBEDDING_DIMENSIONS,
        max_retries=FORMAL_EMBEDDING_MAX_RETRIES,
        timeout=FORMAL_EMBEDDING_TIMEOUT_SECONDS,
    )

    load_started = perf_counter()
    dense_retriever = load_chroma_index(
        chunks_path=chunks_path,
        index_dir=index_dir,
        embedding_model=model,
        embedding_model_name=FORMAL_EMBEDDING_MODEL,
        embedding_dimensions=FORMAL_EMBEDDING_DIMENSIONS,
        embedding_template=TITLE_CHUNK_TEXT_V1,
        top_k=FORMAL_TOP_K,
    )
    index_load_latency_ms = (perf_counter() - load_started) * 1000
    dense_metadata = {
        "dense_backend": "chroma",
        "embedding_provider": "dashscope",
        "embedding_model": FORMAL_EMBEDDING_MODEL,
        "embedding_dimensions": FORMAL_EMBEDDING_DIMENSIONS,
        "embedding_template": TITLE_CHUNK_TEXT_V1,
        "index_dir": _display_path(index_dir),
        "index_load_latency_ms": index_load_latency_ms,
    }
    dense_results, dense_summary = evaluate_retriever(
        questions=questions,
        passages=passages,
        questions_path=questions_path,
        chunks_path=chunks_path,
        output_dir=dense_dir,
        retriever=dense_retriever,
        retriever_name="dense",
        top_k=FORMAL_TOP_K,
        recall_ks=FORMAL_RECALL_KS,
        run_metadata=dense_metadata,
        print_summary=False,
    )
    _validate_completed_run(
        dense_results,
        dense_summary,
        expected_question_count=expected_question_count,
        expected_result_count=min(FORMAL_TOP_K, expected_chunk_count),
    )

    hybrid_retriever = HybridRetriever(
        bm25_retriever=BM25Retriever(
            passages,
            top_k=FORMAL_HYBRID_CANDIDATE_K,
        ),
        dense_retriever=dense_retriever,
        top_k=FORMAL_TOP_K,
        candidate_k=FORMAL_HYBRID_CANDIDATE_K,
        weights=FORMAL_HYBRID_WEIGHTS,
        rrf_k=FORMAL_HYBRID_RRF_K,
    )
    hybrid_results, hybrid_summary = evaluate_retriever(
        questions=questions,
        passages=passages,
        questions_path=questions_path,
        chunks_path=chunks_path,
        output_dir=hybrid_dir,
        retriever=hybrid_retriever,
        retriever_name="hybrid",
        top_k=FORMAL_TOP_K,
        recall_ks=FORMAL_RECALL_KS,
        run_metadata=dense_metadata
        | {
            "fusion": "weighted_rrf",
            "component_retrievers": ["bm25", "dense"],
            "component_candidate_k": FORMAL_HYBRID_CANDIDATE_K,
            "weights": list(FORMAL_HYBRID_WEIGHTS),
            "rrf_k": FORMAL_HYBRID_RRF_K,
        },
        print_summary=False,
    )
    _validate_completed_run(
        hybrid_results,
        hybrid_summary,
        expected_question_count=expected_question_count,
        expected_result_count=min(FORMAL_TOP_K, expected_chunk_count),
    )

    dense_vs_bm25 = dense_dir / "comparison_vs_bm25.json"
    hybrid_vs_bm25 = hybrid_dir / "comparison_vs_bm25.json"
    hybrid_vs_dense = hybrid_dir / "comparison_vs_dense.json"
    compare_retrieval_runs(
        baseline_results_path=bm25_dir / "results.jsonl",
        candidate_results_path=dense_results,
        baseline_summary_path=bm25_dir / "summary.json",
        candidate_summary_path=dense_summary,
        output_path=dense_vs_bm25,
        recall_ks=FORMAL_RECALL_KS,
    )
    compare_retrieval_runs(
        baseline_results_path=bm25_dir / "results.jsonl",
        candidate_results_path=hybrid_results,
        baseline_summary_path=bm25_dir / "summary.json",
        candidate_summary_path=hybrid_summary,
        output_path=hybrid_vs_bm25,
        recall_ks=FORMAL_RECALL_KS,
    )
    compare_retrieval_runs(
        baseline_results_path=dense_results,
        candidate_results_path=hybrid_results,
        baseline_summary_path=dense_summary,
        candidate_summary_path=hybrid_summary,
        output_path=hybrid_vs_dense,
        recall_ks=FORMAL_RECALL_KS,
    )

    return {
        "status": "awaiting_joint_analysis",
        "question_count": expected_question_count,
        "top_k": FORMAL_TOP_K,
        "dense_summary": _display_path(dense_summary),
        "hybrid_summary": _display_path(hybrid_summary),
        "comparisons": [
            _display_path(dense_vs_bm25),
            _display_path(hybrid_vs_bm25),
            _display_path(hybrid_vs_dense),
        ],
        "mean_document_recall_at_20": {
            "bm25": _read_json(bm25_dir / "summary.json")[
                "mean_document_recall_at_20"
            ],
            "dense": _read_json(dense_summary)["mean_document_recall_at_20"],
            "hybrid": _read_json(hybrid_summary)["mean_document_recall_at_20"],
        },
    }


def _preflight(
    *,
    questions_path: Path,
    chunks_path: Path,
    index_dir: Path,
    bm25_dir: Path,
    dense_dir: Path,
    hybrid_dir: Path,
    expected_question_count: int,
    expected_chunk_count: int,
) -> tuple[list[dict[str, Any]], ChunkStore]:
    for path in (questions_path, chunks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required formal input does not exist: {path}")
    if not (index_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Formal Chroma index is incomplete: {index_dir}")
    for output_dir in (dense_dir, hybrid_dir):
        if output_dir.exists():
            raise FileExistsError(f"Formal retrieval output already exists: {output_dir}")

    questions = load_selected_questions(questions_path)
    if len(questions) != expected_question_count:
        raise ValueError(
            "Formal question count mismatch: "
            f"expected {expected_question_count}, found {len(questions)}"
        )
    chunk_store = ChunkStore.from_jsonl(chunks_path)
    if len(chunk_store) != expected_chunk_count:
        raise ValueError(
            "Formal chunk count mismatch: "
            f"expected {expected_chunk_count}, found {len(chunk_store)}"
        )
    _validate_bm25_baseline(
        bm25_dir,
        questions_path=questions_path,
        chunks_path=chunks_path,
        expected_question_count=expected_question_count,
        expected_chunk_count=expected_chunk_count,
    )
    return questions, chunk_store


def _validate_bm25_baseline(
    bm25_dir: Path,
    *,
    questions_path: Path,
    chunks_path: Path,
    expected_question_count: int,
    expected_chunk_count: int,
) -> None:
    results_path = bm25_dir / "results.jsonl"
    summary_path = bm25_dir / "summary.json"
    if not results_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Formal BM25 artifacts are incomplete: {bm25_dir}")
    summary = _read_json(summary_path)
    expected = {
        "retriever": "bm25",
        "question_count": expected_question_count,
        "successful_question_count": expected_question_count,
        "error_count": 0,
        "passage_count": expected_chunk_count,
        "top_k": FORMAL_TOP_K,
        "questions_path": _display_path(questions_path),
        "chunks_path": _display_path(chunks_path),
    }
    for key, expected_value in expected.items():
        if summary.get(key) != expected_value:
            raise ValueError(
                f"Formal BM25 {key} mismatch: "
                f"expected {expected_value!r}, found {summary.get(key)!r}"
            )
    if _count_jsonl(results_path) != expected_question_count:
        raise ValueError("Formal BM25 results count mismatch")


def _validate_completed_run(
    results_path: Path,
    summary_path: Path,
    *,
    expected_question_count: int,
    expected_result_count: int,
) -> None:
    summary = _read_json(summary_path)
    if summary.get("successful_question_count") != expected_question_count:
        raise RuntimeError(f"Retrieval run contains errors: {summary_path}")
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != expected_question_count:
        raise RuntimeError(f"Retrieval result count mismatch: {results_path}")
    if any(len(record["retrieved_passages"]) != expected_result_count for record in records):
        raise RuntimeError(f"Retrieval candidate count mismatch: {results_path}")


def _count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run formal Dense and Hybrid retrieval for joint analysis."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_FORMAL_QUESTIONS_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_FORMAL_CHUNKS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_FORMAL_INDEX_DIR)
    parser.add_argument("--bm25-dir", type=Path, default=DEFAULT_FORMAL_BM25_DIR)
    parser.add_argument("--dense-dir", type=Path, default=DEFAULT_FORMAL_DENSE_DIR)
    parser.add_argument("--hybrid-dir", type=Path, default=DEFAULT_FORMAL_HYBRID_DIR)
    args = parser.parse_args()
    summary = run_formal_retriever_selection(
        questions_path=resolve_path(args.questions),
        chunks_path=resolve_path(args.chunks),
        index_dir=resolve_path(args.index_dir),
        bm25_dir=resolve_path(args.bm25_dir),
        dense_dir=resolve_path(args.dense_dir),
        hybrid_dir=resolve_path(args.hybrid_dir),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
