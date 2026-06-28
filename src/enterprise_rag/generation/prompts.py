"""Stable prompt and context rendering for enterprise QA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence


UNSUPPORTED_ANSWER = (
    "The provided context does not contain enough information to answer this "
    "question."
)


@dataclass(frozen=True)
class PromptDefinition:
    """A serializable chat prompt with one stable rendering path."""

    id: str
    description: str
    system_template: str
    user_template: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    def render(self, *, question: str, context: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_template},
            {
                "role": "user",
                "content": self.user_template.format(
                    question=question,
                    context=context,
                ),
            },
        ]


ENTERPRISE_QA_JSON_V1 = PromptDefinition(
    id="enterprise_qa_json_v1",
    description=(
        "Answer an enterprise knowledge-base question with strict chunk citations."
    ),
    system_template=(
        "You are a careful enterprise knowledge-base question-answering assistant. "
        "Use only the provided chunks. Before writing the final response, silently "
        "choose the smallest complete set of chunks that jointly supports every "
        "fact in the answer. Do not output your reasoning. Return only valid JSON "
        "with exactly two keys: answer and cited_chunk_ids. The answer must be a "
        "non-empty string. cited_chunk_ids must be a list of chunk_id strings copied "
        "exactly from the provided context, with no duplicates. Do not output "
        "document IDs, Markdown, code fences, or additional fields. A supported "
        "answer must cite at least one chunk. If the chunks are insufficient, answer "
        f'exactly "{UNSUPPORTED_ANSWER}" and return an empty cited_chunk_ids list.'
    ),
    user_template=(
        "Question:\n{question}\n\n"
        "Context:\n{context}\n\n"
        "Return only this JSON shape:\n"
        '{{"answer": "...", "cited_chunk_ids": ["chunk_id"]}}'
    ),
)


def render_context(chunks: Sequence[dict[str, Any]]) -> str:
    """Render ranked chunks without leaking document IDs or gold labels."""
    blocks: list[str] = []
    for expected_rank, chunk in enumerate(chunks, start=1):
        rank = chunk.get("rank")
        if rank != expected_rank:
            raise ValueError(
                f"Context chunk rank mismatch: expected {expected_rank}, found {rank!r}"
            )
        chunk_id = str(chunk.get("passage_id") or "").strip()
        if not chunk_id:
            raise ValueError(f"Context chunk at rank {rank} is missing passage_id")
        title = str(chunk.get("title") or "").strip()
        text = str(chunk.get("text") or "").strip()
        if not text:
            raise ValueError(f"Context chunk {chunk_id} has empty text")
        blocks.append(
            "\n".join(
                [
                    f"--- BEGIN CHUNK rank={rank} ---",
                    f"chunk_id: {chunk_id}",
                    f"title: {title}",
                    "text:",
                    text,
                    f"--- END CHUNK rank={rank} ---",
                ]
            )
        )
    return "\n\n".join(blocks)
