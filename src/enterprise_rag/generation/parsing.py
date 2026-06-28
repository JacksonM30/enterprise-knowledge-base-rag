"""Strict parsing and citation validation for generated answers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Collection

from enterprise_rag.generation.prompts import UNSUPPORTED_ANSWER


class GenerationParseError(ValueError):
    """Raised when model output does not match the answer JSON schema."""


class CitationValidationError(ValueError):
    """Raised when citations violate context or supported-answer rules."""


@dataclass(frozen=True)
class ParsedAnswer:
    answer: str
    cited_chunk_ids: tuple[str, ...]


def parse_generation_output(
    raw_output: str,
    *,
    allowed_chunk_ids: Collection[str],
) -> ParsedAnswer:
    """Parse exact answer JSON and constrain citations to supplied chunks."""
    if not isinstance(raw_output, str):
        raise GenerationParseError("Model output must be a string")
    try:
        payload = json.loads(_strip_one_markdown_fence(raw_output))
    except json.JSONDecodeError as exc:
        raise GenerationParseError(f"Model output is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise GenerationParseError("Model output JSON must be an object")
    expected_keys = {"answer", "cited_chunk_ids"}
    if set(payload) != expected_keys:
        raise GenerationParseError(
            "Model output JSON must contain exactly answer and cited_chunk_ids"
        )
    answer = payload["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise GenerationParseError("answer must be a non-empty string")
    citations = payload["cited_chunk_ids"]
    if not isinstance(citations, list) or not all(
        isinstance(chunk_id, str) and bool(chunk_id) for chunk_id in citations
    ):
        raise GenerationParseError("cited_chunk_ids must be a list of strings")
    if len(citations) != len(set(citations)):
        raise CitationValidationError("cited_chunk_ids must not contain duplicates")
    allowed = set(allowed_chunk_ids)
    unknown = [chunk_id for chunk_id in citations if chunk_id not in allowed]
    if unknown:
        raise CitationValidationError(
            f"cited_chunk_ids contain IDs outside the supplied context: {unknown}"
        )
    is_unsupported = answer == UNSUPPORTED_ANSWER
    if is_unsupported and citations:
        raise CitationValidationError(
            "The unsupported answer must have an empty cited_chunk_ids list"
        )
    if not is_unsupported and not citations:
        raise CitationValidationError(
            "A supported answer must cite at least one supplied chunk"
        )
    return ParsedAnswer(answer=answer, cited_chunk_ids=tuple(citations))


def _strip_one_markdown_fence(raw_output: str) -> str:
    stripped = raw_output.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 3 or lines[-1].strip() != "```":
        return stripped
    opening = lines[0].strip().lower()
    if opening not in {"```", "```json"}:
        return stripped
    return "\n".join(lines[1:-1]).strip()
