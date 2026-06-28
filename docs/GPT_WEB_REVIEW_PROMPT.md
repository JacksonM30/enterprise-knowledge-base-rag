# GPT-5.5 High Web Review Prompt

Use this prompt only after the 36-question GLM evaluation is complete. Upload
these existing artifacts directly; do not create a separate review bundle:

1. `outputs/enterprise_rag/generation/formal_qwen36_plus_v1/results.jsonl`
2. `outputs/enterprise_rag/formal_v1/core_questions.jsonl`
3. the GLM full-run `results.json`
4. the GLM full-run `corrected_questions.jsonl`

Paste the following instruction into GPT-5.5 High:

```text
Review all 36 enterprise RAG answer records in the uploaded files.

Join records strictly by question_id. Treat core_questions.jsonl as the
original gold data and corrected_questions.jsonl as the GLM evaluator's
possibly corrected gold data. The generation results contain the generated
answer, supplied top-five chunks, and cited_chunk_ids. The GLM results contain
the first judge's metrics, correction decisions, reasons, and errors.

For every question:

1. Judge whether the generated answer addresses the question and is factually
   consistent with the best-supported gold answer.
2. Estimate answer completeness against the relevant answer facts.
3. Inspect every cited_chunk_id against the exact chunk text in the generation
   record. Decide whether that chunk supports the answer claim for which it is
   needed. A chunk from the correct document is not automatically supporting
   evidence.
4. List important answer claims that lack support from the cited chunks.
5. Review any GLM document correction by comparing the original and corrected
   expected document IDs, gold answers, correction reasons, and available
   document/chunk evidence. State whether the correction appears justified.
6. Compare your judgment with the GLM result and identify substantive
   disagreements.

Special rule for qst_0190: it is an intentional preserved generation-format
failure. Do not repair or reinterpret its bare refusal. Mark it as a pipeline
failure with answer correctness false, completeness 0, and citation support
not applicable.

Return exactly 36 JSONL objects, one per line, sorted by question_id. Do not
wrap them in a Markdown code fence and do not add prose before or after them.
Use this exact schema:

{
  "question_id": "qst_0000",
  "answer_correct": true,
  "completeness_pct": 100,
  "citation_support": [
    {
      "chunk_id": "dsid_...::chunk_0000",
      "supported": true,
      "reason": "short evidence-grounded reason"
    }
  ],
  "unsupported_answer_claims": [],
  "gold_correction_justified": true,
  "agrees_with_glm": true,
  "disagreement": null,
  "pipeline_failure": null,
  "verdict_reason": "one concise final explanation"
}

Use null for gold_correction_justified when no correction was attempted. Use
an empty citation_support list only when the generation artifact has no cited
chunks. Keep verdict_reason concise, but preserve enough detail to audit every
false or disputed judgment.
```

This output is a required second-model review. Report it separately from
**EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge**. Do not call it human review
or a reproducible automatic benchmark score.
