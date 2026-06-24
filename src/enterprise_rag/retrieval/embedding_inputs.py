"""Versioned text rendering for document embeddings."""

from __future__ import annotations

from enterprise_rag.retrieval.types import Passage


TITLE_CHUNK_TEXT_V1 = "title_chunk_text_v1"


def render_document_embedding_input(
    passage: Passage,
    template_id: str = TITLE_CHUNK_TEXT_V1,
) -> str:
    """Render one Passage for document embedding without mutating source text."""
    if template_id != TITLE_CHUNK_TEXT_V1:
        raise ValueError(f"Unsupported document embedding template: {template_id}")

    title = passage.title.strip()
    if not title:
        return passage.text
    return f"{title}\n\n{passage.text}"
