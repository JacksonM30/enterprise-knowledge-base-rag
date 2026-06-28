"""Rerank frozen formal Dense candidates with Qwen3 Reranker."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from enterprise_rag.corpus.release import sha256_file
from enterprise_rag.evaluation.reranking import (
    aggregate_reranking_records,
    reranking_metrics,
)
from enterprise_rag.model_clients.rerankers import get_reranker
from enterprise_rag.retrieval.reranker import RerankCallTrace, Reranker
from enterprise_rag.retrieval.reranking import RerankingRetrievalTrace
from enterprise_rag.runners.artifacts import (
    PROJECT_ROOT,
    reranking_trace_record,
    resolve_path,
    retrieval_record,
    retrieval_result_from_record,
)
from enterprise_rag.runners.build_formal_dense_index import (
    FORMAL_CHUNK_COUNT,
    FORMAL_EMBEDDING_DIMENSIONS,
    FORMAL_EMBEDDING_MODEL,
)


DEFAULT_DENSE_RETRIEVAL_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/formal_dense_text_embedding_v4_d1024_v1"
)
DEFAULT_SMOKE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/reranking/formal_dense_qwen3_rerank_smoke_v1"
)
DEFAULT_FULL_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/reranking/formal_dense_qwen3_rerank_v1"
)
FORMAL_RERANKING_SCHEMA_VERSION = "enterprise_reranking_v1"
FORMAL_RERANKER_MODEL = "qwen3-rerank"
FORMAL_QUESTION_COUNT = 36
FORMAL_CANDIDATE_K = 20
FORMAL_TOP_K = 5
FORMAL_SMOKE_QUESTION_IDS = (
    "qst_0011",
    "qst_0128",
    "qst_0210",
    "qst_0236",
    "qst_0327",
)


def run_formal_reranking(
    *,
    mode: str,
    dense_retrieval_dir: Path = DEFAULT_DENSE_RETRIEVAL_DIR,
    output_dir: Path | None = None,
    reranker: Reranker | None = None,
    expected_source_question_count: int = FORMAL_QUESTION_COUNT,
    expected_passage_count: int = FORMAL_CHUNK_COUNT,
    smoke_question_ids: Sequence[str] = FORMAL_SMOKE_QUESTION_IDS,
) -> dict[str, Any]:
    """Rerank a frozen Dense artifact subset or the complete formal run."""
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be 'smoke' or 'full'")
    resolved_output_dir = output_dir or (
        DEFAULT_SMOKE_OUTPUT_DIR if mode == "smoke" else DEFAULT_FULL_OUTPUT_DIR
    )
    source_records, source_summary = _preflight(
        dense_retrieval_dir=dense_retrieval_dir,
        output_dir=resolved_output_dir,
        expected_source_question_count=expected_source_question_count,
        expected_passage_count=expected_passage_count,
    )
    selected_records = _select_records(
        source_records,
        mode=mode,
        smoke_question_ids=smoke_question_ids,
    )
    model = reranker or get_reranker("dashscope", model=FORMAL_RERANKER_MODEL)
    source_results_path = dense_retrieval_dir / "results.jsonl"
    run_metadata = {
        "mode": mode,
        "candidate_retriever": "dense",
        "candidate_k": FORMAL_CANDIDATE_K,
        "top_k": FORMAL_TOP_K,
        "reranker_provider": model.provider_name,
        "reranker_model": model.model_name,
        "instruction": model.instruction,
        "source_results_path": _display_path(source_results_path),
        "source_results_sha256": sha256_file(source_results_path),
        "embedding_model": source_summary["embedding_model"],
        "embedding_dimensions": source_summary["embedding_dimensions"],
    }
    records = [
        _rerank_source_record(record, reranker=model, run_metadata=run_metadata)
        for record in selected_records
    ]
    summary = aggregate_reranking_records(records, final_k=FORMAL_TOP_K)
    summary.update(
        run_metadata
        | {
            "schema_version": FORMAL_RERANKING_SCHEMA_VERSION,
            "selected_question_ids": [record["question"]["id"] for record in records],
        }
    )

    resolved_output_dir.mkdir(parents=True)
    results_path = resolved_output_dir / "results.jsonl"
    summary_path = resolved_output_dir / "summary.json"
    with results_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "mode": mode,
        "results_path": _display_path(results_path),
        "summary_path": _display_path(summary_path),
        "successful_question_count": summary["successful_question_count"],
        "error_count": summary["error_count"],
        "mean_initial_document_recall_at_5": summary.get(
            "mean_initial_document_recall_at_5"
        ),
        "mean_reranked_document_recall_at_5": summary.get(
            "mean_reranked_document_recall_at_5"
        ),
        "fixed_question_ids": summary["fixed_question_ids"],
        "regressed_question_ids": summary["regressed_question_ids"],
    }


def _rerank_source_record(
    source_record: dict[str, Any],
    *,
    reranker: Reranker,
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    question = dict(source_record["question"])
    candidates = tuple(
        retrieval_result_from_record(record)
        for record in source_record["retrieved_passages"]
    )
    started_at = perf_counter()
    try:
        response = reranker.rerank_with_trace(
            str(question["text"]),
            candidates,
            top_n=FORMAL_TOP_K,
        )
        if len(response.results) != FORMAL_TOP_K:
            raise ValueError(
                "Reranker result count mismatch: "
                f"expected {FORMAL_TOP_K}, found {len(response.results)}"
            )
        trace = RerankingRetrievalTrace(
            query=str(question["text"]),
            candidates=candidates,
            results=response.results,
            candidate_k=FORMAL_CANDIDATE_K,
            top_k=FORMAL_TOP_K,
            first_stage_latency_ms=float(source_record["latency_ms"]),
            rerank=response.trace,
        )
        return {
            "schema_version": FORMAL_RERANKING_SCHEMA_VERSION,
            "question": question,
            "run": dict(run_metadata),
            "trace": reranking_trace_record(trace),
            "metrics": reranking_metrics(
                candidates,
                response.results,
                question["expected_doc_ids"],
                final_k=FORMAL_TOP_K,
            ),
            "error": None,
        }
    except Exception as exc:
        rerank_latency_ms = (perf_counter() - started_at) * 1000
        error = {"type": type(exc).__name__, "message": str(exc)}
        failed_trace = RerankCallTrace(
            provider=reranker.provider_name,
            model=reranker.model_name,
            status="error",
            latency_ms=rerank_latency_ms,
            candidate_count=len(candidates),
            result_count=0,
            instruction=reranker.instruction,
            error=error,
        )
        first_stage_latency_ms = float(source_record["latency_ms"])
        return {
            "schema_version": FORMAL_RERANKING_SCHEMA_VERSION,
            "question": question,
            "run": dict(run_metadata),
            "trace": {
                "query": str(question["text"]),
                "candidate_k": FORMAL_CANDIDATE_K,
                "top_k": FORMAL_TOP_K,
                "initial_candidates": [
                    retrieval_record(candidate) for candidate in candidates
                ],
                "reranked_results": [],
                "latency_ms": {
                    "first_stage": first_stage_latency_ms,
                    "rerank": rerank_latency_ms,
                    "total": first_stage_latency_ms + rerank_latency_ms,
                },
                "reranker": asdict(failed_trace),
            },
            "metrics": None,
            "error": error,
        }


def _preflight(
    *,
    dense_retrieval_dir: Path,
    output_dir: Path,
    expected_source_question_count: int,
    expected_passage_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if output_dir.exists():
        raise FileExistsError(f"Reranking output already exists: {output_dir}")
    results_path = dense_retrieval_dir / "results.jsonl"
    summary_path = dense_retrieval_dir / "summary.json"
    if not results_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"Formal Dense retrieval artifacts are incomplete: {dense_retrieval_dir}"
        )
    summary = _read_json(summary_path)
    expected_summary = {
        "retriever": "dense",
        "question_count": expected_source_question_count,
        "successful_question_count": expected_source_question_count,
        "error_count": 0,
        "passage_count": expected_passage_count,
        "top_k": FORMAL_CANDIDATE_K,
        "embedding_model": FORMAL_EMBEDDING_MODEL,
        "embedding_dimensions": FORMAL_EMBEDDING_DIMENSIONS,
    }
    for key, expected_value in expected_summary.items():
        if summary.get(key) != expected_value:
            raise ValueError(
                f"Formal Dense {key} mismatch: "
                f"expected {expected_value!r}, found {summary.get(key)!r}"
            )
    records = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != expected_source_question_count:
        raise ValueError("Formal Dense result count mismatch")
    question_ids: set[str] = set()
    for record in records:
        question_id = str(record["question"]["id"])
        if question_id in question_ids:
            raise ValueError(f"Duplicate Dense question ID: {question_id}")
        question_ids.add(question_id)
        if record.get("error") is not None:
            raise ValueError(f"Dense source contains an error: {question_id}")
        candidates = record.get("retrieved_passages")
        if not isinstance(candidates, list) or len(candidates) != FORMAL_CANDIDATE_K:
            raise ValueError(
                f"Dense source must contain 20 candidates for {question_id}"
            )
        restored = [
            retrieval_result_from_record(candidate) for candidate in candidates
        ]
        if [result.rank for result in restored] != list(
            range(1, FORMAL_CANDIDATE_K + 1)
        ):
            raise ValueError(f"Dense candidate ranks are invalid: {question_id}")
    return records, summary


def _select_records(
    records: Sequence[dict[str, Any]],
    *,
    mode: str,
    smoke_question_ids: Sequence[str],
) -> list[dict[str, Any]]:
    if mode == "full":
        return list(records)
    by_id = {str(record["question"]["id"]): record for record in records}
    missing = [
        question_id
        for question_id in smoke_question_ids
        if question_id not in by_id
    ]
    if missing:
        raise ValueError(f"Smoke questions are missing from Dense artifacts: {missing}")
    return [by_id[question_id] for question_id in smoke_question_ids]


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
        description="Rerank frozen formal Dense candidates with Qwen3 Reranker."
    )
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument(
        "--dense-retrieval-dir",
        type=Path,
        default=DEFAULT_DENSE_RETRIEVAL_DIR,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    summary = run_formal_reranking(
        mode=args.mode,
        dense_retrieval_dir=resolve_path(args.dense_retrieval_dir),
        output_dir=resolve_path(args.output_dir) if args.output_dir else None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
