"""Prepare and run the formal 36-question answer evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from enterprise_rag.corpus.release import sha256_file
from enterprise_rag.evaluation.enterprise_rag_bench import (
    EVALUATOR_VERSION,
    UPSTREAM_COMMIT,
    LocalDocument,
    evaluate_answer_rows,
)
from enterprise_rag.evaluation.glm_judge import GLM52Judge, JudgeTransport
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


FORMAL_QUESTION_COUNT = 36
FORCE_ZERO_QUESTION_ID = "qst_0190"
FORMAL_SMOKE_QUESTION_IDS = (
    "qst_0011",
    "qst_0013",
    "qst_0016",
    "qst_0183",
    FORCE_ZERO_QUESTION_ID,
)
DEFAULT_GENERATION_RESULTS = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/generation/formal_qwen36_plus_v1/results.jsonl"
)
DEFAULT_QUESTIONS = PROJECT_ROOT / "outputs/enterprise_rag/formal_v1/core_questions.jsonl"
DEFAULT_CORPUS_MANIFEST = PROJECT_ROOT / "outputs/enterprise_rag/formal_v1/manifest.jsonl"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/evaluation/formal_glm52_v1"
)


def prepare_evaluation_input(
    *,
    generation_results_path: Path = DEFAULT_GENERATION_RESULTS,
    questions_path: Path = DEFAULT_QUESTIONS,
    corpus_manifest_path: Path = DEFAULT_CORPUS_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    expected_question_count: int = FORMAL_QUESTION_COUNT,
) -> dict[str, Any]:
    """Build the official answer rows and local provenance manifest offline."""
    generation_results_path = resolve_path(generation_results_path)
    questions_path = resolve_path(questions_path)
    corpus_manifest_path = resolve_path(corpus_manifest_path)
    output_dir = resolve_path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Evaluation output directory already exists: {output_dir}")

    questions = _read_jsonl(questions_path)
    generation_records = _read_jsonl(generation_results_path)
    if len(questions) != expected_question_count:
        raise ValueError(
            f"Expected {expected_question_count} questions, found {len(questions)}"
        )
    if len(generation_records) != expected_question_count:
        raise ValueError(
            f"Expected {expected_question_count} generation records, "
            f"found {len(generation_records)}"
        )

    question_map = _unique_map(questions, "question_id", "question")
    generation_map = _unique_generation_map(generation_records)
    if set(question_map) != set(generation_map):
        raise ValueError("Generation and core-question ID sets do not match")

    answers: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    referenced_doc_ids: set[str] = set()
    for question in questions:
        qid = question["question_id"]
        generation_record = generation_map[qid]
        generation = generation_record.get("generation")
        errors = generation_record.get("errors")
        if not isinstance(generation, dict) or not isinstance(errors, dict):
            raise ValueError(f"Generation record has invalid payload: {qid}")

        if qid == FORCE_ZERO_QUESTION_ID:
            raw_output = generation.get("raw_output")
            if not isinstance(raw_output, str) or not raw_output.strip():
                raise ValueError(f"{qid} is missing its raw failure output")
            if not errors.get("parse"):
                raise ValueError(f"{qid} must retain its generation parse error")
            answer_row = {
                "question_id": qid,
                "answer": raw_output.strip(),
                "document_ids": [],
                "pipeline_failure": "generation_format_failure",
                "force_zero": True,
            }
            failures.append(
                {
                    "question_id": qid,
                    "type": "generation_format_failure",
                    "force_zero": True,
                    "source_error": errors["parse"],
                }
            )
        else:
            if any(errors.get(key) for key in ("provider", "parse", "citation_validation")):
                raise ValueError(f"Unexpected generation failure for {qid}")
            answer = generation.get("answer")
            cited_chunk_ids = generation.get("cited_chunk_ids")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Successful generation record has no answer: {qid}")
            if not isinstance(cited_chunk_ids, list) or not all(
                isinstance(chunk_id, str) for chunk_id in cited_chunk_ids
            ):
                raise ValueError(f"Generation citations are invalid: {qid}")
            document_ids = _derive_cited_document_ids(
                generation_record, cited_chunk_ids=cited_chunk_ids
            )
            if document_ids != generation.get("cited_document_ids"):
                raise ValueError(f"Derived cited document IDs do not match artifact: {qid}")
            answer_row = {
                "question_id": qid,
                "answer": answer.strip(),
                "document_ids": document_ids,
            }
            referenced_doc_ids.update(document_ids)

        referenced_doc_ids.update(question.get("expected_doc_ids") or [])
        answers.append(answer_row)

    corpus_rows = _read_jsonl(corpus_manifest_path)
    corpus_map = _unique_map(corpus_rows, "doc_id", "corpus document")
    document_sources: dict[str, dict[str, Any]] = {}
    for doc_id in sorted(referenced_doc_ids):
        if doc_id not in corpus_map:
            raise ValueError(f"Referenced document is absent from corpus manifest: {doc_id}")
        row = corpus_map[doc_id]
        source_path = resolve_path(row["source_path"])
        if not source_path.is_file():
            raise FileNotFoundError(f"Referenced source file is missing: {source_path}")
        document_sources[doc_id] = {
            "title": row.get("title", ""),
            "source_path": _display_path(source_path),
            "source_sha256": sha256_file(source_path),
        }

    output_dir.mkdir(parents=True)
    answers_path = output_dir / "answers.jsonl"
    _write_jsonl(answers_path, answers)
    input_manifest = {
        "schema_version": "enterprise_answer_evaluation_input_v1",
        "result_label": "EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge",
        "question_count": len(questions),
        "question_ids": [question["question_id"] for question in questions],
        "generation_results_path": _display_path(generation_results_path),
        "generation_results_sha256": sha256_file(generation_results_path),
        "questions_path": _display_path(questions_path),
        "questions_sha256": sha256_file(questions_path),
        "corpus_manifest_path": _display_path(corpus_manifest_path),
        "corpus_manifest_sha256": sha256_file(corpus_manifest_path),
        "answers_path": _display_path(answers_path),
        "answers_sha256": sha256_file(answers_path),
        "upstream_commit": UPSTREAM_COMMIT,
        "evaluator_version": EVALUATOR_VERSION,
        "generation_failures": failures,
        "documents": document_sources,
    }
    manifest_path = output_dir / "input_manifest.json"
    manifest_path.write_text(
        json.dumps(input_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "answers_path": _display_path(answers_path),
        "input_manifest_path": _display_path(manifest_path),
        "question_count": len(answers),
        "generation_failure_count": len(failures),
        "document_count": len(document_sources),
    }


def run_formal_answer_evaluation(
    *,
    mode: str,
    input_dir: Path = DEFAULT_OUTPUT_DIR,
    judge: JudgeTransport | None = None,
    smoke_question_ids: Sequence[str] = FORMAL_SMOKE_QUESTION_IDS,
    expected_question_count: int = FORMAL_QUESTION_COUNT,
) -> dict[str, Any]:
    """Run a paid smoke/full evaluation after all offline checks pass."""
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be 'smoke' or 'full'")
    input_dir = resolve_path(input_dir)
    stage_dir = input_dir / mode
    if stage_dir.exists():
        raise FileExistsError(f"Evaluation stage directory already exists: {stage_dir}")

    manifest_path = input_dir / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    answers_path = resolve_path(manifest["answers_path"])
    questions_path = resolve_path(manifest["questions_path"])
    if sha256_file(answers_path) != manifest["answers_sha256"]:
        raise ValueError("Prepared answers hash does not match input manifest")
    if sha256_file(questions_path) != manifest["questions_sha256"]:
        raise ValueError("Prepared questions hash does not match input manifest")
    if manifest.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError("Prepared evaluator commit does not match active adapter")
    if manifest.get("evaluator_version") != EVALUATOR_VERSION:
        raise ValueError("Prepared evaluator version does not match active adapter")

    answers = _read_jsonl(answers_path)
    questions = _read_jsonl(questions_path)
    if len(answers) != expected_question_count or len(questions) != expected_question_count:
        raise ValueError("Prepared formal input is not the expected complete question set")
    if mode == "smoke":
        answers = _select_rows(answers, smoke_question_ids)
        questions = _select_rows(questions, smoke_question_ids)

    documents = _load_local_documents(manifest.get("documents"))
    active_judge = judge or GLM52Judge()
    try:
        stage_dir.mkdir()
    except FileExistsError:
        raise FileExistsError(
            f"Evaluation stage directory already exists: {stage_dir}"
        ) from None

    result = evaluate_answer_rows(
        answers=answers,
        questions=questions,
        documents=documents,
        judge=active_judge,
        force_zero_question_ids={FORCE_ZERO_QUESTION_ID},
    )

    results_path = stage_dir / "results.json"
    corrected_questions_path = stage_dir / "corrected_questions.jsonl"
    traces_path = stage_dir / "judge_traces.jsonl"
    run_manifest_path = stage_dir / "run_manifest.json"
    results_output = dict(result)
    corrected_questions = results_output.pop("corrected_questions")
    results_path.write_text(
        json.dumps(results_output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(corrected_questions_path, corrected_questions)
    traces = getattr(active_judge, "traces", [])
    _write_jsonl(traces_path, traces)
    run_manifest = {
        "mode": mode,
        "result_label": result["result_label"],
        "question_ids": [question["question_id"] for question in questions],
        "input_manifest_path": _display_path(manifest_path),
        "input_manifest_sha256": sha256_file(manifest_path),
        "results_path": _display_path(results_path),
        "results_sha256": sha256_file(results_path),
        "corrected_questions_path": _display_path(corrected_questions_path),
        "corrected_questions_sha256": sha256_file(corrected_questions_path),
        "judge_traces_path": _display_path(traces_path),
        "judge_traces_sha256": sha256_file(traces_path),
        "upstream_commit": UPSTREAM_COMMIT,
        "evaluator_version": EVALUATOR_VERSION,
    }
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "mode": mode,
        "question_count": len(questions),
        "results_path": _display_path(results_path),
        "corrected_questions_path": _display_path(corrected_questions_path),
        "judge_traces_path": _display_path(traces_path),
        "aggregate_stats": result["aggregate_stats"],
    }


def _derive_cited_document_ids(
    generation_record: dict[str, Any], *, cited_chunk_ids: list[str]
) -> list[str]:
    context = generation_record.get("context")
    chunks = context.get("chunks") if isinstance(context, dict) else None
    if not isinstance(chunks, list):
        raise ValueError("Generation context chunks are missing")
    chunk_to_doc: dict[str, str] = {}
    for chunk in chunks:
        chunk_id = chunk.get("passage_id") if isinstance(chunk, dict) else None
        doc_id = chunk.get("doc_id") if isinstance(chunk, dict) else None
        if not isinstance(chunk_id, str) or not isinstance(doc_id, str):
            raise ValueError("Generation context chunk identity is invalid")
        chunk_to_doc[chunk_id] = doc_id
    try:
        return _dedupe(chunk_to_doc[chunk_id] for chunk_id in cited_chunk_ids)
    except KeyError as exc:
        raise ValueError(f"Cited chunk is outside generation context: {exc.args[0]}") from exc


def _load_local_documents(raw_documents: Any) -> dict[str, LocalDocument]:
    if not isinstance(raw_documents, dict):
        raise ValueError("Input manifest documents must be an object")
    documents: dict[str, LocalDocument] = {}
    for doc_id, raw in raw_documents.items():
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid document entry: {doc_id}")
        source_path = resolve_path(raw["source_path"])
        if sha256_file(source_path) != raw["source_sha256"]:
            raise ValueError(f"Source document hash mismatch: {doc_id}")
        title = str(raw.get("title") or "")
        source_text = source_path.read_text(encoding="utf-8")
        content = _remove_leading_title(source_text, title)
        documents[doc_id] = LocalDocument(
            doc_id=doc_id,
            title=title,
            content=content,
            source_path=_display_path(source_path),
        )
    return documents


def _remove_leading_title(source_text: str, title: str) -> str:
    lines = source_text.splitlines()
    first_nonempty = next((index for index, line in enumerate(lines) if line.strip()), None)
    if first_nonempty is not None and lines[first_nonempty].strip() == title.strip():
        return "\n".join(lines[first_nonempty + 1 :]).strip()
    return source_text.strip()


def _select_rows(
    rows: list[dict[str, Any]], question_ids: Sequence[str]
) -> list[dict[str, Any]]:
    row_map = _unique_map(rows, "question_id", "selected row")
    missing = [question_id for question_id in question_ids if question_id not in row_map]
    if missing:
        raise ValueError(f"Smoke question IDs are missing: {missing}")
    return [row_map[question_id] for question_id in question_ids]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row {line_number} is not an object: {path}")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _unique_map(
    rows: list[dict[str, Any]], key: str, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label} row is missing {key}")
        if value in result:
            raise ValueError(f"Duplicate {label} ID: {value}")
        result[value] = row
    return result


def _unique_generation_map(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        question = row.get("question")
        qid = question.get("id") if isinstance(question, dict) else None
        if not isinstance(qid, str) or not qid:
            raise ValueError("Generation record is missing question.id")
        if qid in result:
            raise ValueError(f"Duplicate generation question ID: {qid}")
        result[qid] = row
    return result


def _dedupe(values: Any) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "smoke", "full"), required=True)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--generation-results", type=Path, default=DEFAULT_GENERATION_RESULTS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--corpus-manifest", type=Path, default=DEFAULT_CORPUS_MANIFEST)
    args = parser.parse_args()

    if args.mode == "prepare":
        result = prepare_evaluation_input(
            generation_results_path=args.generation_results,
            questions_path=args.questions,
            corpus_manifest_path=args.corpus_manifest,
            output_dir=args.input_dir,
        )
    else:
        result = run_formal_answer_evaluation(mode=args.mode, input_dir=args.input_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
