from __future__ import annotations

import unittest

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


class GenerationPromptTest(unittest.TestCase):
    def test_renderer_uses_only_rank_chunk_id_title_and_text(self) -> None:
        chunks = [
            {
                "rank": 1,
                "passage_id": "chunk_1",
                "doc_id": "secret_doc",
                "title": "Operations",
                "text": "Rollback takes five minutes.",
                "metadata": {"expected_doc_ids": ["secret_gold"]},
            }
        ]

        context = render_context(chunks)
        messages = ENTERPRISE_QA_JSON_V1.render(
            question="How long does rollback take?",
            context=context,
        )
        rendered = "\n".join(message["content"] for message in messages)

        self.assertIn("--- BEGIN CHUNK rank=1 ---", rendered)
        self.assertIn("chunk_id: chunk_1", rendered)
        self.assertIn("title: Operations", rendered)
        self.assertIn("Rollback takes five minutes.", rendered)
        self.assertNotIn("secret_doc", rendered)
        self.assertNotIn("secret_gold", rendered)
        self.assertNotIn("expected_doc_ids", rendered)

    def test_renderer_rejects_non_contiguous_ranks(self) -> None:
        with self.assertRaisesRegex(ValueError, "rank mismatch"):
            render_context(
                [
                    {
                        "rank": 2,
                        "passage_id": "chunk_1",
                        "title": "Title",
                        "text": "Body",
                    }
                ]
            )


class GenerationParsingTest(unittest.TestCase):
    def test_parses_valid_json_and_one_code_fence(self) -> None:
        direct = parse_generation_output(
            '{"answer":"Five minutes.","cited_chunk_ids":["chunk_1"]}',
            allowed_chunk_ids={"chunk_1"},
        )
        fenced = parse_generation_output(
            '```json\n{"answer":"Five minutes.",'
            '"cited_chunk_ids":["chunk_1"]}\n```',
            allowed_chunk_ids={"chunk_1"},
        )

        self.assertEqual(direct.answer, "Five minutes.")
        self.assertEqual(direct.cited_chunk_ids, ("chunk_1",))
        self.assertEqual(fenced, direct)

    def test_parses_exact_unsupported_answer(self) -> None:
        parsed = parse_generation_output(
            f'{{"answer":{_json_string(UNSUPPORTED_ANSWER)},"cited_chunk_ids":[]}}',
            allowed_chunk_ids={"chunk_1"},
        )

        self.assertEqual(parsed.answer, UNSUPPORTED_ANSWER)
        self.assertEqual(parsed.cited_chunk_ids, ())

    def test_rejects_schema_errors(self) -> None:
        cases = (
            ("not json", "valid JSON"),
            ("[]", "must be an object"),
            ('{"answer":"x","cited_chunk_ids":[],"analysis":"x"}', "exactly"),
            ('{"answer":"","cited_chunk_ids":[]}', "non-empty"),
            ('{"answer":"x","cited_chunk_ids":"chunk_1"}', "list of strings"),
        )
        for raw, message in cases:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(GenerationParseError, message):
                    parse_generation_output(raw, allowed_chunk_ids={"chunk_1"})

    def test_rejects_invalid_citations_and_unsupported_pairing(self) -> None:
        cases = (
            (
                '{"answer":"x","cited_chunk_ids":["chunk_1","chunk_1"]}',
                "duplicates",
            ),
            ('{"answer":"x","cited_chunk_ids":["outside"]}', "outside"),
            ('{"answer":"x","cited_chunk_ids":[]}', "must cite"),
            (
                f'{{"answer":{_json_string(UNSUPPORTED_ANSWER)},'
                '"cited_chunk_ids":["chunk_1"]}',
                "empty",
            ),
        )
        for raw, message in cases:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(CitationValidationError, message):
                    parse_generation_output(raw, allowed_chunk_ids={"chunk_1"})


def _json_string(value: str) -> str:
    import json

    return json.dumps(value)


if __name__ == "__main__":
    unittest.main()
