from __future__ import annotations

from copy import deepcopy
import unittest

from langchain_core.embeddings import Embeddings

from enterprise_rag.retrieval.embedding_inputs import (
    TITLE_CHUNK_TEXT_V1,
    render_document_embedding_input,
)
from enterprise_rag.retrieval.types import Passage


class RecordingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.document_inputs: list[str] = []
        self.query_inputs: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_inputs.extend(texts)
        return [[float(index)] for index, _ in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        self.query_inputs.append(text)
        return [1.0]


class EmbeddingInputTests(unittest.TestCase):
    def test_title_chunk_text_v1_renders_stripped_title_and_original_body(self) -> None:
        passage = Passage(
            id="doc_1::chunk_0000",
            title="  Rollback Procedure  ",
            text="  Keep body whitespace unchanged.  ",
        )

        rendered = render_document_embedding_input(passage)

        self.assertEqual(
            rendered,
            "Rollback Procedure\n\n  Keep body whitespace unchanged.  ",
        )

    def test_blank_title_falls_back_to_original_body(self) -> None:
        passage = Passage(
            id="doc_1::chunk_0000",
            title=" \n\t ",
            text="Original body",
        )

        self.assertEqual(
            render_document_embedding_input(passage),
            passage.text,
        )

    def test_unknown_template_is_rejected(self) -> None:
        passage = Passage(id="chunk_1", text="Body", title="Title")

        with self.assertRaisesRegex(ValueError, "Unsupported.*template"):
            render_document_embedding_input(passage, "unknown_template")

    def test_rendering_does_not_mutate_passage(self) -> None:
        passage = Passage(
            id="chunk_1",
            text="Body",
            title=" Title ",
            metadata={"heading_path": ["Operations"], "doc_id": "doc_1"},
        )
        before = deepcopy(passage)

        render_document_embedding_input(passage, TITLE_CHUNK_TEXT_V1)

        self.assertEqual(passage, before)

    def test_fake_embedding_receives_rendered_document_and_raw_query(self) -> None:
        passage = Passage(id="chunk_1", text="Body", title="Title")
        query = "  What is the rollback procedure?  "
        model = RecordingEmbeddings()

        model.embed_documents([render_document_embedding_input(passage)])
        model.embed_query(query)

        self.assertEqual(model.document_inputs, ["Title\n\nBody"])
        self.assertEqual(model.query_inputs, [query])


if __name__ == "__main__":
    unittest.main()
