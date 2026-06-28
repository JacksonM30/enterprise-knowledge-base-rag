"""Run inspectable retrieval baselines over EnterpriseRAG chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.embeddings import Embeddings

from enterprise_rag.corpus.enterprise_rag import load_selected_questions
from enterprise_rag.evaluation.comparison import compare_retrieval_runs
from enterprise_rag.evaluation.retrieval import (
    DEFAULT_RECALL_KS,
    aggregate_retrieval_records,
    document_retrieval_metrics,
)
from enterprise_rag.model_clients.embeddings import get_embedding_model
from enterprise_rag.model_clients.providers import DASHSCOPE_OPENAI_BASE_URL
from enterprise_rag.retrieval.base import Retriever
from enterprise_rag.retrieval.bm25 import BM25Retriever
from enterprise_rag.retrieval.dense import DenseRetriever
from enterprise_rag.retrieval.embedding_cache import EmbeddingCacheSpec, cache_path_for
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.passages import load_chunk_passages
from enterprise_rag.retrieval.types import Passage
from enterprise_rag.runners.artifacts import PROJECT_ROOT, retrieval_record, resolve_path


DEFAULT_QUESTIONS_PATH = (
    PROJECT_ROOT / "outputs/enterprise_rag/confluence_questions_v0.jsonl"
)
DEFAULT_CHUNKS_PATH = (
    PROJECT_ROOT / "outputs/enterprise_rag/mini_corpus_v0/chunks.jsonl"
)
DEFAULT_BM25_OUTPUT_DIR = PROJECT_ROOT / "outputs/enterprise_rag/retrieval/bm25_v1"
DEFAULT_DENSE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/dense_text_embedding_v4_d1024_v1"
)
DEFAULT_HYBRID_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/hybrid_rrf_bm25_dense_v1"
)
DEFAULT_EMBEDDING_CACHE_DIR = PROJECT_ROOT / "outputs/enterprise_rag/embedding_cache"
DEFAULT_EMBEDDING_MODEL = "text-embedding-v4"
DEFAULT_EMBEDDING_DIMENSIONS = 1024
DEFAULT_HYBRID_CANDIDATE_K = 20
DEFAULT_HYBRID_WEIGHTS = (0.5, 0.5)
DEFAULT_HYBRID_RRF_K = 60
SCHEMA_VERSION = "enterprise_retrieval_v1"


def run_enterprise_retrieval(
    *,
    questions_path: Path,
    chunks_path: Path,
    output_dir: Path,
    retriever_name: str = "bm25",
    top_k: int = 10,
    recall_ks: tuple[int, ...] = DEFAULT_RECALL_KS,
    print_summary: bool = True,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    embedding_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
    embedding_model: Embeddings | None = None,
    hybrid_candidate_k: int = DEFAULT_HYBRID_CANDIDATE_K,
    hybrid_weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS,
    hybrid_rrf_k: int = DEFAULT_HYBRID_RRF_K,
    require_embedding_cache_hit: bool = False,
) -> tuple[Path, Path]:
    """Run one retrieval baseline and write per-question and summary artifacts."""
    if not recall_ks:
        raise ValueError("recall_ks must not be empty")
    if top_k < max(recall_ks):
        raise ValueError(f"top_k must be at least {max(recall_ks)}")

    questions = load_selected_questions(questions_path)
    passages = load_chunk_passages(chunks_path)
    _validate_expected_documents(questions, passages)

    index_started = perf_counter()
    retriever = _build_retriever(
        retriever_name,
        passages,
        top_k=top_k,
        embedding_model_name=embedding_model_name,
        embedding_dimensions=embedding_dimensions,
        embedding_cache_dir=embedding_cache_dir,
        embedding_model=embedding_model,
        hybrid_candidate_k=hybrid_candidate_k,
        hybrid_weights=hybrid_weights,
        hybrid_rrf_k=hybrid_rrf_k,
        require_embedding_cache_hit=require_embedding_cache_hit,
    )
    index_build_latency_ms = (perf_counter() - index_started) * 1000

    run_metadata = _run_metadata(
        retriever,
        retriever_name=retriever_name,
        top_k=top_k,
        embedding_cache_dir=embedding_cache_dir,
    )
    return evaluate_retriever(
        questions=questions,
        passages=passages,
        questions_path=questions_path,
        chunks_path=chunks_path,
        output_dir=output_dir,
        retriever=retriever,
        retriever_name=retriever_name,
        top_k=top_k,
        recall_ks=recall_ks,
        run_metadata=run_metadata,
        index_build_latency_ms=index_build_latency_ms,
        print_summary=print_summary,
    )


def evaluate_retriever(
    *,
    questions: list[dict[str, Any]],
    passages: list[Passage],
    questions_path: Path,
    chunks_path: Path,
    output_dir: Path,
    retriever: Retriever,
    retriever_name: str,
    top_k: int,
    recall_ks: tuple[int, ...],
    run_metadata: dict[str, Any] | None = None,
    index_build_latency_ms: float = 0.0,
    print_summary: bool = True,
) -> tuple[Path, Path]:
    """Evaluate an already-built retriever and write standard artifacts."""
    if not recall_ks:
        raise ValueError("recall_ks must not be empty")
    if top_k < max(recall_ks):
        raise ValueError(f"top_k must be at least {max(recall_ks)}")
    _validate_expected_documents(questions, passages)

    effective_metadata = dict(run_metadata or {})
    effective_metadata.update(
        {
            "retriever": retriever_name,
            "top_k": top_k,
        }
    )
    records = [
        _retrieve_question(
            question,
            retriever=retriever,
            run_metadata=effective_metadata,
            recall_ks=recall_ks,
        )
        for question in questions
    ]
    summary = aggregate_retrieval_records(records, recall_ks=recall_ks)
    summary.update(
        effective_metadata
        | {
            "schema_version": SCHEMA_VERSION,
            "question_count": len(questions),
            "passage_count": len(passages),
            "index_build_latency_ms": index_build_latency_ms,
            "questions_path": _display_path(questions_path),
            "chunks_path": _display_path(chunks_path),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"
    with results_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if print_summary:
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return results_path, summary_path


def _retrieve_question(
    question: dict[str, Any],
    *,
    retriever: Retriever,
    run_metadata: dict[str, Any],
    recall_ks: tuple[int, ...],
) -> dict[str, Any]:
    question_record = {
        "id": str(question["question_id"]),
        "text": str(question["question"]),
        "type": str(question.get("question_type") or "unknown"),
        "expected_doc_ids": [
            str(doc_id) for doc_id in question.get("expected_doc_ids") or []
        ],
        "gold_answer": question.get("gold_answer"),
        "source_types": list(question.get("source_types") or []),
    }
    started = perf_counter()
    try:
        results = retriever.retrieve(
            question_record["text"],
            top_k=int(run_metadata["top_k"]),
        )
        latency_ms = (perf_counter() - started) * 1000
        retrieved_doc_ids = [
            str(result.passage.metadata["doc_id"]) for result in results
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "question": question_record,
            "run": dict(run_metadata),
            "retrieved_passages": [retrieval_record(result) for result in results],
            "retrieved_doc_ids": retrieved_doc_ids,
            "retrieved_unique_doc_ids": list(dict.fromkeys(retrieved_doc_ids)),
            "metrics": document_retrieval_metrics(
                retrieved_doc_ids,
                question_record["expected_doc_ids"],
                recall_ks=recall_ks,
            ),
            "latency_ms": latency_ms,
            "error": None,
        }
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "question": question_record,
            "run": dict(run_metadata),
            "retrieved_passages": [],
            "retrieved_doc_ids": [],
            "retrieved_unique_doc_ids": [],
            "metrics": None,
            "latency_ms": (perf_counter() - started) * 1000,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


def _build_retriever(
    name: str,
    passages: list[Passage],
    *,
    top_k: int,
    embedding_model_name: str,
    embedding_dimensions: int,
    embedding_cache_dir: Path,
    embedding_model: Embeddings | None,
    hybrid_candidate_k: int,
    hybrid_weights: tuple[float, float],
    hybrid_rrf_k: int,
    require_embedding_cache_hit: bool,
) -> Retriever:
    if name == "bm25":
        return BM25Retriever(passages, top_k=top_k)
    if name in {"dense", "hybrid"}:
        model = embedding_model or get_embedding_model(
            provider="dashscope",
            model=embedding_model_name,
            dimensions=embedding_dimensions,
        )
        cache_spec = EmbeddingCacheSpec(
            namespace="enterprise_rag_mini_corpus_v0",
            provider="dashscope",
            model=embedding_model_name,
            dimensions=embedding_dimensions,
            base_url=DASHSCOPE_OPENAI_BASE_URL,
        )
        if require_embedding_cache_hit:
            expected_cache_path = cache_path_for(
                cache_dir=embedding_cache_dir,
                passages=passages,
                spec=cache_spec,
            )
            if not expected_cache_path.exists():
                raise RuntimeError(
                    "Required embedding cache is missing: "
                    f"{expected_cache_path}. Refusing to embed corpus passages."
                )
        dense_retriever = DenseRetriever(
            passages,
            embedding_model=model,
            embedding_cache_dir=embedding_cache_dir,
            embedding_cache_spec=cache_spec,
            top_k=hybrid_candidate_k if name == "hybrid" else top_k,
        )
        if name == "dense":
            return dense_retriever
        return HybridRetriever(
            bm25_retriever=BM25Retriever(passages, top_k=hybrid_candidate_k),
            dense_retriever=dense_retriever,
            top_k=top_k,
            candidate_k=hybrid_candidate_k,
            weights=hybrid_weights,
            rrf_k=hybrid_rrf_k,
        )
    raise ValueError(f"Unsupported retrieval baseline: {name}")


def _run_metadata(
    retriever: Retriever,
    *,
    retriever_name: str,
    top_k: int,
    embedding_cache_dir: Path,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "retriever": retriever_name,
        "top_k": top_k,
    }
    dense_retriever = (
        retriever.dense_retriever
        if isinstance(retriever, HybridRetriever)
        else retriever
    )
    if isinstance(dense_retriever, DenseRetriever):
        metadata.update(dense_retriever.cache_info.as_run_metadata())
        cache_path = metadata.get("embedding_cache_path")
        if cache_path is not None:
            metadata["embedding_cache_path"] = _display_path(Path(cache_path))
        metadata["embedding_cache_dir"] = _display_path(embedding_cache_dir)
    if isinstance(retriever, HybridRetriever):
        metadata.update(
            {
                "fusion": "weighted_rrf",
                "component_retrievers": ["bm25", "dense"],
                "component_candidate_k": retriever.candidate_k,
                "weights": list(retriever.weights),
                "rrf_k": retriever.rrf_k,
            }
        )
    return metadata


def _validate_expected_documents(
    questions: list[dict[str, Any]],
    passages: list[Passage],
) -> None:
    corpus_doc_ids = {str(passage.metadata["doc_id"]) for passage in passages}
    missing_by_question: dict[str, list[str]] = {}
    for question in questions:
        expected = [str(doc_id) for doc_id in question.get("expected_doc_ids") or []]
        if not expected:
            raise ValueError(
                f"Question {question.get('question_id')} has no expected_doc_ids"
            )
        missing = sorted(set(expected) - corpus_doc_ids)
        if missing:
            missing_by_question[str(question["question_id"])] = missing
    if missing_by_question:
        raise ValueError(
            "Expected documents are missing from the chunk corpus: "
            + json.dumps(missing_by_question, sort_keys=True)
        )


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an EnterpriseRAG retrieval baseline."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--retriever",
        choices=["bm25", "dense", "hybrid"],
        default="bm25",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--recall-ks",
        type=int,
        nargs="+",
        default=list(DEFAULT_RECALL_KS),
        help="Rank cutoffs used for document recall and gold chunk hit metrics.",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument(
        "--embedding-dimensions",
        type=int,
        default=DEFAULT_EMBEDDING_DIMENSIONS,
    )
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        default=DEFAULT_EMBEDDING_CACHE_DIR,
    )
    parser.add_argument(
        "--compare-bm25",
        action="store_true",
        help="Write comparison_vs_bm25.json.",
    )
    parser.add_argument(
        "--compare-dense",
        action="store_true",
        help="Write comparison_vs_dense.json.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = {
            "bm25": DEFAULT_BM25_OUTPUT_DIR,
            "dense": DEFAULT_DENSE_OUTPUT_DIR,
            "hybrid": DEFAULT_HYBRID_OUTPUT_DIR,
        }[args.retriever]
    results_path, summary_path = run_enterprise_retrieval(
        questions_path=resolve_path(args.questions),
        chunks_path=resolve_path(args.chunks),
        output_dir=resolve_path(output_dir),
        retriever_name=args.retriever,
        top_k=args.top_k,
        recall_ks=tuple(args.recall_ks),
        print_summary=True,
        embedding_model_name=args.embedding_model,
        embedding_dimensions=args.embedding_dimensions,
        embedding_cache_dir=resolve_path(args.embedding_cache_dir),
        require_embedding_cache_hit=args.retriever == "hybrid",
    )
    if args.compare_bm25:
        comparison = compare_retrieval_runs(
            baseline_results_path=DEFAULT_BM25_OUTPUT_DIR / "results.jsonl",
            candidate_results_path=results_path,
            baseline_summary_path=DEFAULT_BM25_OUTPUT_DIR / "summary.json",
            candidate_summary_path=summary_path,
            output_path=resolve_path(output_dir) / "comparison_vs_bm25.json",
        )
        print(json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True))
    if args.compare_dense:
        if args.retriever != "hybrid":
            parser.error("--compare-dense requires --retriever hybrid")
        comparison = compare_retrieval_runs(
            baseline_results_path=DEFAULT_DENSE_OUTPUT_DIR / "results.jsonl",
            candidate_results_path=results_path,
            baseline_summary_path=DEFAULT_DENSE_OUTPUT_DIR / "summary.json",
            candidate_summary_path=summary_path,
            output_path=resolve_path(output_dir) / "comparison_vs_dense.json",
        )
        print(json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
