"""Generate cited answers from the frozen formal reranked top five."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Sequence

from enterprise_rag.corpus.release import sha256_file
from enterprise_rag.generation.parsing import (
    CitationValidationError,
    GenerationParseError,
    parse_generation_output,
)
from enterprise_rag.generation.prompts import (
    ENTERPRISE_QA_JSON_V1,
    UNSUPPORTED_ANSWER,
    render_context,
)
from enterprise_rag.model_clients import get_llm_profile
from enterprise_rag.model_clients.profiles import PROFILES
from enterprise_rag.runners.artifacts import (
    PROJECT_ROOT,
    resolve_path,
    retrieval_result_from_record,
)
from enterprise_rag.runners.run_formal_reranking import (
    FORMAL_CANDIDATE_K,
    FORMAL_QUESTION_COUNT,
    FORMAL_RERANKER_MODEL,
    FORMAL_RERANKING_SCHEMA_VERSION,
    FORMAL_TOP_K,
)


DEFAULT_RERANKING_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/reranking/formal_dense_qwen3_rerank_v1"
)
DEFAULT_SMOKE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/generation/formal_qwen3_8b_smoke_v1"
)
DEFAULT_FULL_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/generation/formal_qwen3_8b_v1"
)
QWEN36_PLUS_SMOKE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/generation/formal_qwen36_plus_smoke_v1"
)
QWEN36_PLUS_FULL_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/generation/formal_qwen36_plus_v1"
)
FORMAL_GENERATION_SCHEMA_VERSION = "enterprise_generation_v1"
FORMAL_MODEL_PROFILE = "enterprise_qa_qwen_v1"
QWEN36_PLUS_MODEL_PROFILE = "enterprise_qa_qwen36_plus_v1"
FORMAL_SMOKE_QUESTION_IDS = (
    "qst_0011",
    "qst_0013",
    "qst_0016",
    "qst_0183",
    "qst_0327",
)


def run_formal_generation(
    *,
    mode: str,
    reranking_dir: Path = DEFAULT_RERANKING_DIR,
    output_dir: Path | None = None,
    model: Any | None = None,
    model_profile: str = FORMAL_MODEL_PROFILE,
    expected_source_question_count: int = FORMAL_QUESTION_COUNT,
    smoke_question_ids: Sequence[str] = FORMAL_SMOKE_QUESTION_IDS,
) -> dict[str, Any]:
    """Generate answers for a smoke subset or all frozen formal questions."""
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be 'smoke' or 'full'")
    if model_profile not in PROFILES:
        raise ValueError(f"Unknown model profile: {model_profile}")
    resolved_output_dir = output_dir or _default_output_dir(
        mode=mode,
        model_profile=model_profile,
    )
    source_records = _preflight(
        reranking_dir=reranking_dir,
        output_dir=resolved_output_dir,
        expected_source_question_count=expected_source_question_count,
    )
    selected_records = _select_records(
        source_records,
        mode=mode,
        smoke_question_ids=smoke_question_ids,
    )

    # Model construction happens only after every local source check passes.
    chat_model = model or get_llm_profile(model_profile)
    profile = PROFILES[model_profile]
    source_results_path = reranking_dir / "results.jsonl"
    run_metadata = {
        "mode": mode,
        "model_profile": model_profile,
        "provider": profile["provider"],
        "model": profile["model"],
        "model_parameters": {
            key: value
            for key, value in profile.items()
            if key not in {"provider", "model"}
        },
        "prompt_id": ENTERPRISE_QA_JSON_V1.id,
        "source_results_path": _display_path(source_results_path),
        "source_results_sha256": sha256_file(source_results_path),
    }

    resolved_output_dir.mkdir(parents=True)
    results_path = resolved_output_dir / "results.jsonl"
    records: list[dict[str, Any]] = []
    with results_path.open("x", encoding="utf-8") as handle:
        for source_record in selected_records:
            record = _generate_source_record(
                source_record,
                model=chat_model,
                run_metadata=run_metadata,
            )
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()

    summary = _generation_summary(records, run_metadata=run_metadata)
    summary_path = resolved_output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    official_export_path: Path | None = None
    if summary["successful_question_count"] == len(selected_records):
        official_export_path = resolved_output_dir / "official_answers.jsonl"
        _write_official_export(official_export_path, records)

    return {
        "mode": mode,
        "results_path": _display_path(results_path),
        "summary_path": _display_path(summary_path),
        "official_export_path": (
            _display_path(official_export_path) if official_export_path else None
        ),
        "question_count": len(records),
        "successful_question_count": summary["successful_question_count"],
        "error_count": summary["error_count"],
        "unsupported_count": summary["unsupported_count"],
    }


def _generate_source_record(
    source_record: dict[str, Any],
    *,
    model: Any,
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    question = _public_question(source_record["question"])
    chunks = [dict(chunk) for chunk in source_record["trace"]["reranked_results"]]
    context_chunk_ids = [str(chunk["passage_id"]) for chunk in chunks]
    context_document_ids = _unique_document_ids(chunks)
    context = render_context(chunks)
    messages = ENTERPRISE_QA_JSON_V1.render(
        question=question["text"],
        context=context,
    )
    raw_output: str | None = None
    answer: str | None = None
    cited_chunk_ids: list[str] = []
    cited_document_ids: list[str] = []
    usage: dict[str, int] | None = None
    request_id: str | None = None
    errors: dict[str, dict[str, str] | None] = {
        "provider": None,
        "parse": None,
        "citation_validation": None,
    }

    started_at = perf_counter()
    try:
        response = model.invoke(messages)
        raw_output = _response_text(response)
        usage = _response_usage(response)
        request_id = _response_request_id(response)
    except Exception as exc:
        errors["provider"] = _error_record(exc)
    latency_ms = (perf_counter() - started_at) * 1000

    if raw_output is not None:
        try:
            parsed = parse_generation_output(
                raw_output,
                allowed_chunk_ids=context_chunk_ids,
            )
            answer = parsed.answer
            cited_chunk_ids = list(parsed.cited_chunk_ids)
            cited_document_ids = _document_ids_for_citations(
                cited_chunk_ids,
                chunks,
            )
        except CitationValidationError as exc:
            errors["citation_validation"] = _error_record(exc)
        except GenerationParseError as exc:
            errors["parse"] = _error_record(exc)

    return {
        "schema_version": FORMAL_GENERATION_SCHEMA_VERSION,
        "question": question,
        "run": dict(run_metadata),
        "context": {
            "chunks": chunks,
            "chunk_ids": context_chunk_ids,
            "document_ids": context_document_ids,
        },
        "prompt": {
            "definition": ENTERPRISE_QA_JSON_V1.as_dict(),
            "messages": messages,
        },
        "generation": {
            "raw_output": raw_output,
            "answer": answer,
            "cited_chunk_ids": cited_chunk_ids,
            "cited_document_ids": cited_document_ids,
            "latency_ms": latency_ms,
            "usage": usage,
            "request_id": request_id,
        },
        "errors": errors,
    }


def _preflight(
    *,
    reranking_dir: Path,
    output_dir: Path,
    expected_source_question_count: int,
) -> list[dict[str, Any]]:
    if output_dir.exists():
        raise FileExistsError(f"Generation output already exists: {output_dir}")
    results_path = reranking_dir / "results.jsonl"
    summary_path = reranking_dir / "summary.json"
    if not results_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"Formal reranking artifacts are incomplete: {reranking_dir}"
        )
    summary = _read_json(summary_path)
    expected_summary = {
        "schema_version": FORMAL_RERANKING_SCHEMA_VERSION,
        "mode": "full",
        "candidate_retriever": "dense",
        "candidate_k": FORMAL_CANDIDATE_K,
        "top_k": FORMAL_TOP_K,
        "reranker_provider": "dashscope",
        "reranker_model": FORMAL_RERANKER_MODEL,
        "question_count": expected_source_question_count,
        "successful_question_count": expected_source_question_count,
        "error_count": 0,
    }
    for key, expected_value in expected_summary.items():
        if summary.get(key) != expected_value:
            raise ValueError(
                f"Formal reranking {key} mismatch: expected {expected_value!r}, "
                f"found {summary.get(key)!r}"
            )
    records = _read_jsonl(results_path)
    if len(records) != expected_source_question_count:
        raise ValueError("Formal reranking result count mismatch")
    question_ids: set[str] = set()
    for record in records:
        if record.get("schema_version") != FORMAL_RERANKING_SCHEMA_VERSION:
            raise ValueError("Formal reranking record schema mismatch")
        question = record.get("question")
        if not isinstance(question, dict):
            raise ValueError("Formal reranking record is missing question")
        question_id = str(question.get("id") or "").strip()
        if not question_id:
            raise ValueError("Formal reranking question is missing an ID")
        if question_id in question_ids:
            raise ValueError(f"Duplicate reranking question ID: {question_id}")
        question_ids.add(question_id)
        _validate_question(question, question_id=question_id)
        if record.get("error") is not None:
            raise ValueError(f"Reranking source contains an error: {question_id}")
        run = record.get("run")
        _validate_source_run(run, question_id=question_id)
        trace = record.get("trace")
        _validate_source_trace(trace, question=question, question_id=question_id)
        chunks = trace.get("reranked_results") if isinstance(trace, dict) else None
        if not isinstance(chunks, list) or len(chunks) != FORMAL_TOP_K:
            raise ValueError(
                f"Reranking source must contain five final chunks: {question_id}"
            )
        restored = [retrieval_result_from_record(chunk) for chunk in chunks]
        if [result.rank for result in restored] != list(range(1, FORMAL_TOP_K + 1)):
            raise ValueError(f"Reranked ranks are invalid: {question_id}")
        if len({result.passage.id for result in restored}) != FORMAL_TOP_K:
            raise ValueError(f"Reranked chunk IDs are duplicated: {question_id}")
        render_context(chunks)
    selected_ids = summary.get("selected_question_ids")
    if selected_ids != [record["question"]["id"] for record in records]:
        raise ValueError("Reranking summary question order does not match results")
    return records


def _validate_question(question: dict[str, Any], *, question_id: str) -> None:
    for key in ("text", "type"):
        if not isinstance(question.get(key), str) or not question[key].strip():
            raise ValueError(f"Reranking question {question_id} has invalid {key}")
    source_types = question.get("source_types")
    if not isinstance(source_types, list) or not all(
        isinstance(source_type, str) and source_type for source_type in source_types
    ):
        raise ValueError(f"Reranking question {question_id} has invalid source_types")


def _validate_source_run(run: Any, *, question_id: str) -> None:
    expected = {
        "mode": "full",
        "candidate_retriever": "dense",
        "candidate_k": FORMAL_CANDIDATE_K,
        "top_k": FORMAL_TOP_K,
        "reranker_provider": "dashscope",
        "reranker_model": FORMAL_RERANKER_MODEL,
    }
    if not isinstance(run, dict):
        raise ValueError(f"Reranking source run is invalid: {question_id}")
    for key, expected_value in expected.items():
        if run.get(key) != expected_value:
            raise ValueError(
                f"Reranking source {key} mismatch for {question_id}: "
                f"expected {expected_value!r}, found {run.get(key)!r}"
            )


def _validate_source_trace(
    trace: Any,
    *,
    question: dict[str, Any],
    question_id: str,
) -> None:
    if not isinstance(trace, dict):
        raise ValueError(f"Reranking trace is invalid: {question_id}")
    expected = {
        "query": question["text"],
        "candidate_k": FORMAL_CANDIDATE_K,
        "top_k": FORMAL_TOP_K,
    }
    for key, expected_value in expected.items():
        if trace.get(key) != expected_value:
            raise ValueError(
                f"Reranking trace {key} mismatch for {question_id}: "
                f"expected {expected_value!r}, found {trace.get(key)!r}"
            )
    reranker = trace.get("reranker")
    expected_reranker = {
        "provider": "dashscope",
        "model": FORMAL_RERANKER_MODEL,
        "status": "success",
        "result_count": FORMAL_TOP_K,
    }
    if not isinstance(reranker, dict):
        raise ValueError(f"Reranking call trace is invalid: {question_id}")
    for key, expected_value in expected_reranker.items():
        if reranker.get(key) != expected_value:
            raise ValueError(
                f"Reranking call {key} mismatch for {question_id}: "
                f"expected {expected_value!r}, found {reranker.get(key)!r}"
            )


def _select_records(
    records: Sequence[dict[str, Any]],
    *,
    mode: str,
    smoke_question_ids: Sequence[str],
) -> list[dict[str, Any]]:
    if mode == "full":
        return list(records)
    by_id = {str(record["question"]["id"]): record for record in records}
    missing = [question_id for question_id in smoke_question_ids if question_id not in by_id]
    if missing:
        raise ValueError(f"Smoke questions are missing from reranking artifacts: {missing}")
    return [by_id[question_id] for question_id in smoke_question_ids]


def _default_output_dir(*, mode: str, model_profile: str) -> Path:
    directories = {
        FORMAL_MODEL_PROFILE: {
            "smoke": DEFAULT_SMOKE_OUTPUT_DIR,
            "full": DEFAULT_FULL_OUTPUT_DIR,
        },
        QWEN36_PLUS_MODEL_PROFILE: {
            "smoke": QWEN36_PLUS_SMOKE_OUTPUT_DIR,
            "full": QWEN36_PLUS_FULL_OUTPUT_DIR,
        },
    }
    try:
        return directories[model_profile][mode]
    except KeyError as exc:
        raise ValueError(
            f"No formal generation output directory for profile: {model_profile}"
        ) from exc


def _public_question(question: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(question["id"]),
        "text": str(question["text"]),
        "type": str(question["type"]),
        "source_types": list(question["source_types"]),
    }


def _unique_document_ids(chunks: Sequence[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(_chunk_document_id(chunk) for chunk in chunks))


def _document_ids_for_citations(
    cited_chunk_ids: Sequence[str],
    chunks: Sequence[dict[str, Any]],
) -> list[str]:
    chunk_to_document = {
        str(chunk["passage_id"]): _chunk_document_id(chunk) for chunk in chunks
    }
    return list(dict.fromkeys(chunk_to_document[chunk_id] for chunk_id in cited_chunk_ids))


def _chunk_document_id(chunk: dict[str, Any]) -> str:
    doc_id = str(chunk.get("doc_id") or "").strip()
    if not doc_id:
        raise ValueError(f"Context chunk {chunk.get('passage_id')} is missing doc_id")
    return doc_id


def _response_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if not isinstance(content, str):
        raise TypeError("Chat model response content must be a string")
    return content


def _response_usage(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        metadata = getattr(response, "response_metadata", None)
        usage = metadata.get("token_usage") if isinstance(metadata, dict) else None
    if not isinstance(usage, dict):
        return None
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
    }
    normalized: dict[str, int] = {}
    for target, candidates in aliases.items():
        value = next((usage[key] for key in candidates if usage.get(key) is not None), None)
        if value is not None:
            normalized[target] = int(value)
    return normalized or None


def _response_request_id(response: Any) -> str | None:
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        value = metadata.get("request_id") or metadata.get("id")
        if value is not None:
            return str(value)
    value = getattr(response, "id", None)
    return str(value) if value is not None else None


def _generation_summary(
    records: Sequence[dict[str, Any]],
    *,
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    successful = [record for record in records if _record_succeeded(record)]
    failed = [record for record in records if not _record_succeeded(record)]
    citation_counts = [
        len(record["generation"]["cited_chunk_ids"]) for record in successful
    ]
    latencies = [float(record["generation"]["latency_ms"]) for record in records]
    usage_records = [
        record["generation"]["usage"]
        for record in records
        if record["generation"]["usage"] is not None
    ]
    return {
        "schema_version": FORMAL_GENERATION_SCHEMA_VERSION,
        **run_metadata,
        "question_count": len(records),
        "successful_question_count": len(successful),
        "error_count": len(failed),
        "failed_question_ids": [record["question"]["id"] for record in failed],
        "provider_error_count": sum(
            record["errors"]["provider"] is not None for record in records
        ),
        "parse_error_count": sum(
            record["errors"]["parse"] is not None for record in records
        ),
        "citation_validation_error_count": sum(
            record["errors"]["citation_validation"] is not None for record in records
        ),
        "unsupported_count": sum(
            record["generation"]["answer"] == UNSUPPORTED_ANSWER
            for record in successful
        ),
        "citation_count": {
            "total": sum(citation_counts),
            "mean": mean(citation_counts) if citation_counts else None,
            "min": min(citation_counts) if citation_counts else None,
            "max": max(citation_counts) if citation_counts else None,
        },
        "generation_latency_ms": {
            "mean": mean(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "token_usage": {
            key: sum(int(usage.get(key, 0)) for usage in usage_records)
            for key in ("input_tokens", "output_tokens", "total_tokens")
        },
        "usage_record_count": len(usage_records),
        "selected_question_ids": [record["question"]["id"] for record in records],
    }


def _record_succeeded(record: dict[str, Any]) -> bool:
    return all(error is None for error in record["errors"].values())


def _write_official_export(path: Path, records: Sequence[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            generation = record["generation"]
            payload = {
                "question_id": record["question"]["id"],
                "answer": generation["answer"],
                "document_ids": generation["cited_document_ids"],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _error_record(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate cited answers from frozen formal reranking artifacts."
    )
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument(
        "--reranking-dir",
        type=Path,
        default=DEFAULT_RERANKING_DIR,
    )
    parser.add_argument(
        "--model-profile",
        choices=(FORMAL_MODEL_PROFILE, QWEN36_PLUS_MODEL_PROFILE),
        default=FORMAL_MODEL_PROFILE,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = run_formal_generation(
        mode=args.mode,
        reranking_dir=resolve_path(args.reranking_dir),
        output_dir=resolve_path(args.output_dir) if args.output_dir else None,
        model_profile=args.model_profile,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
