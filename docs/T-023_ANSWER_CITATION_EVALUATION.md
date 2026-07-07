# T-023: T-007 Closure and GLM-5.2 Evaluation

## Summary

Accept `qst_0190` as a real generation failure and close T-007 before
implementing evaluation. Then add a GLM-5.2 Chat Completions adapter, build a
36-row evaluation input, and run the pinned EnterpriseRAG-Bench evaluation
logic first as a smoke test and then over the complete core set.

The automatic result must be named **EnterpriseRAG-Bench v1 rubric / GLM-5.2
judge**. It is not an official GPT-5.4 leaderboard score. Citation support and
the final answer review are performed as a second-model review with GPT-5.5
High in the web application, not described as human evaluation.

## Current Handoff Checkpoint

- Section 1 is complete in commit `ecaaf65`: T-007 is closed with 35 valid
  records and one preserved `qst_0190` format failure, and T-023 is active.
- The code-only official snapshot is preserved under
  `third_party/enterprise_rag_bench_v1/`; its temporary 5.1 GB clone and
  benchmark data were deleted.
- The active evaluator adaptation, GLM adapter, formal runner, four boundary
  tests, and GPT web-review prompt are implemented.
- Offline preparation produced 36 unique answer rows, one forced-zero failure,
  and a verified 55-document source map under
  `outputs/enterprise_rag/evaluation/formal_glm52_v1/`.
- The complete repository suite passes 109 tests, and the offline checkpoint is
  committed as `6c89d2f`.
- A one-request live transport smoke passed on 2026-07-02 using the supplied
  GLM-5.2 endpoint. The stream contained 37 reasoning chunks (789 characters)
  and seven final-content chunks. The adapter returned valid final JSON,
  retained request ID and usage, and persisted no `reasoning_content`; provider
  usage reported 234 reasoning tokens.
- The fixed five-question evaluation smoke passed with 24 error-free judge
  traces and complete artifact validation.
- The approved complete evaluation then finished all 36 questions with 202
  error-free judge traces.
- GPT-5.5 High then completed Section 6's separate 36-record citation and final
  review. All 49 generated citations were inspected, 44 were supported, and
  GLM/GPT correctness agreed on 35/36 questions. T-023 is complete.

## 1. Close T-007 and Commit

- Change the T-007 completion rule so that every one of the 36 questions must
  have an inspectable artifact, while explicit provider, parse, or citation
  failures are allowed.
- Keep `qst_0190` as `generation_format_failure`: preserve its bare refusal,
  parse error, and empty citations without repair or retry.
- Mark T-007 `done` and make T-023 the active task.
- Update ROADMAP, TASKS, T-007, EVALUATION, and DECISIONS to record:
  - 35 structurally valid answers and one explicit generation failure;
  - GLM-5.2 as the independent judge;
  - the pinned official rubric and complete document-correction flow;
  - 64 Confluence-only questions in V1, with 28 remaining after the core set.
- Commit only files related to this checkpoint. Do not include, modify, or
  revert the current uncommitted `docs/DATASET.md` change.
- Suggested commit message: `Close formal answer generation checkpoint`.

## 2. Vendor the Official Evaluator and Add the GLM Adapter

Keep a code-only snapshot of EnterpriseRAG-Bench commit
`56ba6a62cb66bf0a68ff995b1c423680980bf70a` under:

```text
third_party/enterprise_rag_bench_v1/
```

The snapshot contains the official `src/`, evaluation documentation, dependency
files, and MIT license. It intentionally excludes generated corpora, caches,
Git objects, and other large data. Treat this directory as immutable upstream
reference code rather than an installed application dependency.

Derive the active evaluator from the vendored source with the smallest
practical patch. Preserve upstream function bodies, prompts, parsers,
three-judge consensus rules, retry counts, gold correction, and metric formulas
instead of reimplementing them from prose. Add source comments that name the
upstream file and pinned commit. Changes from upstream are limited to:

- injecting the local GLM judge transport in place of `get_llm()`;
- adapting official file/path helpers to this project's frozen artifacts;
- recording richer traces and original/corrected labels;
- forcing the explicit `qst_0190` generation failure to zero.

Do not copy the official interactive CLI, confirmation prompts, repository-wide
path defaults, or unrelated generation/data-building code into the active
package.

Add an evaluation-only judge adapter instead of changing the Qwen generation
client.

Configuration:

- API key: `DASHSCOPE_API_KEY`.
- Base URL: `GLM52_BASE_URL`.
- Model: `glm-5.2`.
- Protocol: `OpenAI(...).chat.completions.create(stream=True)`.
- Use the provider's default thinking behavior: concatenate streamed
  `delta.content` as the final response and discard `delta.reasoning_content`.
  Do not add undocumented thinking or temperature overrides.

Streaming behavior:

- Collect `delta.content` as the final judge response supplied to the official
  JSON extractor.
- Ignore and do not persist `delta.reasoning_content`, which is the model's
  internal streamed reasoning.
- Preserve the rubric's final short decision explanation under the name
  `verdict_reason`. This is normal answer content and is distinct from
  `reasoning_content`.
- Do not implement retries in the transport adapter. Preserve the official
  evaluator's maximum of three attempts for each judge operation.

Trace each judge call with stage, question ID, attempt, final response, request
ID, token usage when supplied, error, and prompt hash. Never save the API key or
internal reasoning stream. Read the user-specific MaaS endpoint only from the
environment rather than committing it.

Directly reuse the following code and behavior from the pinned
EnterpriseRAG-Bench snapshot under its MIT license:

- answer correctness prompt and parsing;
- answer-fact validation;
- three-run document consensus;
- corrected gold answer and fact generation;
- per-question and aggregate formulas.

Only the transport, project artifact boundary, trace output, and explicit
pipeline-failure handling change. The rubric, prompts, retry count,
document-consensus rules, and metric formulas do not.

Primary implementation areas:

```text
third_party/enterprise_rag_bench_v1/              immutable upstream snapshot
src/enterprise_rag/evaluation/glm_judge.py
src/enterprise_rag/evaluation/enterprise_rag_bench.py  attributed adaptation
src/enterprise_rag/runners/run_formal_answer_evaluation.py
```

## 3. Build the 36-Row Evaluation Input

Create two offline artifacts:

- `answers.jsonl`: the official three-field answer shape;
- `input_manifest.json`: project provenance, hashes, and generation failures.

Mapping rules:

- For 35 successful generation records, use parsed `answer` and citation-order
  deduplicated `cited_document_ids`.
- For `qst_0190`, use the actual bare refusal as `answer`, use
  `document_ids=[]`, and mark `generation_format_failure` with
  `force_zero=true` in the manifest.
- Do not ask a judge to rescue `qst_0190`. Its failure-adjusted result is fixed:
  `answer_correct=false`, `completeness_pct=0`, `document_recall_pct=0`, and
  `invalid_extra_docs=0`.
- Require exactly 36 unique IDs matching the core questions.
- Record SHA-256 identities for generation results, core questions, rubric
  commit, and adapter version.
- Build a document ID to local source-path cache from the formal manifest and
  verify that every expected or cited document needed by correction exists.
- Refuse an existing output directory rather than overwriting it.

## 4. Run the GLM Official-Flow Smoke Test

Use these five records:

- `qst_0011`: simple correct answer with cited documents matching gold.
- `qst_0013`: multi-chunk answer from one document.
- `qst_0016`: wrong distractor document that exercises document correction.
- `qst_0183`: complex multi-fact correctness and completeness.
- `qst_0190`: deterministic pipeline-failure zero without a judge call.

Smoke acceptance criteria:

- Final GLM content is parseable by the official JSON extraction behavior.
- Correctness, fact completeness, and document correction all produce
  inspectable records.
- Three-run consensus and any corrected-question artifact are preserved.
- `qst_0190` remains in the five-question denominator with zero scores.
- No `reasoning_content` is persisted.
- Offline fake tests, the full test suite, and `git diff --check` pass before
  any paid request.

Commit the offline implementation checkpoint and obtain explicit approval
before executing the paid smoke test.

### Smoke Result (2026-07-02)

The approved fixed smoke completed all five records and passed the integration
gate. It produced 24 judge traces with no call or parser errors. Every trace has
a request ID and usage record, no trace contains `reasoning_content`, all three
artifact hashes match the run manifest, and `qst_0190` generated no judge call.

| Question | Correct | Completeness | Document recall | Document status |
| --- | ---: | ---: | ---: | --- |
| `qst_0011` | yes | 100.00% | 100.00% | document set matches |
| `qst_0013` | yes | 60.00% | 100.00% | document set matches |
| `qst_0016` | no | 0.00% | 0.00% | original gold confirmed |
| `qst_0183` | yes | 83.33% | 100.00% | document set matches |
| `qst_0190` | no | 0.00% | 0.00% | forced pipeline-failure zero |

Aggregate correctness is `60.00%`, mean completeness is `48.67%`, mean
document recall is `60.00%`, mean invalid extra documents is `0.20`, and the
derived correctness-completeness product is `29.20%`. These values describe a
deliberately selected five-question integration sample and are not the formal
answer-quality estimate.

For `qst_0016`, the first document-consensus run classified both the 30-day
gold document and 90-day candidate as valid. The second run classified the
candidate invalid and exactly confirmed the original gold set, triggering the
pinned evaluator's documented early exit without a third run. No question
changed its original gold labels in this smoke.

The command was retried after the login/conda wrapper returned no final stdout
and artifacts were not initially visible. One complete official artifact set
is preserved, but duplicate provider calls during the opaque retry cannot be
ruled out. This affects cost accounting, not the saved metrics or artifact
identity.

Before the full run, the runner was fixed to atomically reserve the stage
output directory after all local preflight checks and before the first judge
call. A concurrent or repeated process now fails before any paid request. The
complete repository suite passes 110 tests with this reservation boundary.

Artifacts:

```text
outputs/enterprise_rag/evaluation/formal_glm52_v1/smoke/results.json
outputs/enterprise_rag/evaluation/formal_glm52_v1/smoke/corrected_questions.jsonl
outputs/enterprise_rag/evaluation/formal_glm52_v1/smoke/judge_traces.jsonl
outputs/enterprise_rag/evaluation/formal_glm52_v1/smoke/run_manifest.json
```

This gate was completed before Section 5's separately approved formal run.

## 5. Run the 36-Question Formal Evaluation

After a successful smoke test and separate approval, evaluate the full core
set with:

- answer correctness;
- answer-fact completeness;
- document recall;
- invalid extra documents;
- three-run document correction when submitted and expected document sets
  differ.

Generated answers contain structured chunk citations rather than inline answer
citations, so skip the official citation-stripping LLM call. Keep evaluator
question-level parallelism at one while retaining the official per-question
parallel fact/correctness behavior.

Document correction may change the expected document set, gold answer, and
answer facts. Never overwrite the pinned original questions. Preserve both:

```text
original_expected_doc_ids
corrected_expected_doc_ids
original_gold_answer
corrected_gold_answer
document_correction_reasons
corrected
```

The official-compatible corrected metrics are the primary automatic result.
Also preserve original-gold document recall as an audit metric and report how
many questions were corrected. This makes it possible to detect whether a score
changed because the system improved or because the GLM judge changed the gold
set.

Artifacts must include original questions, corrected questions, per-question
judge results, `verdict_reason`, document consensus, final GLM responses and
errors, failure-adjusted 36-question aggregates, and question-type breakdowns.

Report correctness, completeness, document recall, invalid extra documents,
and the official `correctness x completeness` overall score. Retain latency in
artifacts but do not emphasize it in the result report. If all retries for a
judge operation fail, preserve the error and score that operation as zero; do
not remove the question from the denominator.

### Formal Result (2026-07-02)

The approved complete run evaluated all 36 questions and passed every artifact
integrity check:

```text
average correctness                  47.22% (17/36)
average completeness                 51.11%
average corrected document recall    61.11%
average original-gold recall          61.11%
average invalid extra documents        0.44
correctness-completeness product      24.14%
corrected questions                       2
pipeline failures                         1
```

The run produced 202 judge traces. Every call succeeded on its first attempt,
all traces contain request ID and usage, none contains `reasoning_content`, and
the result, corrected-question, and trace hashes match `run_manifest.json`.
Total provider usage was 310,377 tokens, including 116,099 reported reasoning
tokens. `qst_0190` remained in the denominator with zero metrics and no judge
call.

By question type:

| Type | Count | Correctness | Completeness | Document recall |
| --- | ---: | ---: | ---: | ---: |
| Basic | 19 | 73.68% | 68.83% | 78.95% |
| Semantic | 15 | 20.00% | 25.49% | 33.33% |
| Intra-document reasoning | 2 | 0.00% | 75.00% | 100.00% |

Retrieval/citation-document coverage strongly separates outcomes: all 17
correct answers have positive document recall, while all 14 questions with zero
recall are incorrect. Five additional questions have positive recall but remain
incorrect: `qst_0117`, `qst_0248`, `qst_0259`, `qst_0327`, and `qst_0338`.
These are generation, evidence-selection, or gold-rubric review cases rather
than first-stage document misses.

Document correction changed two questions:

- `qst_0128` retained its original gold answer but added two valid candidate
  documents to the expected set.
- `qst_0248` added one valid candidate document and expanded the gold answer to
  require People Ops, Finance, and hiring committee approval in addition to the
  original Hiring Manager and HRBP requirements.

Six generated responses are unsupported answers, including the preserved
`qst_0190` format failure. This GLM result was subsequently checked by the
separate GPT-5.5 High review documented in Section 6.

Artifacts:

```text
outputs/enterprise_rag/evaluation/formal_glm52_v1/full/results.json
outputs/enterprise_rag/evaluation/formal_glm52_v1/full/corrected_questions.jsonl
outputs/enterprise_rag/evaluation/formal_glm52_v1/full/judge_traces.jsonl
outputs/enterprise_rag/evaluation/formal_glm52_v1/full/run_manifest.json
```

## 6. GPT-5.5 High Citation and Final Review

Do not implement a GLM citation-support judge or a manual review interface.
Create one instruction file:

```text
docs/GPT_WEB_REVIEW_PROMPT.md
```

The prompt instructs GPT-5.5 High in the web application to join the uploaded
files by question ID and review:

- answer correctness against gold answer and answer facts;
- answer completeness;
- whether the cited chunks support the answer;
- whether important answer claims lack citation support;
- original versus corrected gold decisions;
- disagreements with the GLM judge;
- `qst_0190` as a pipeline failure that must not be repaired.

The user uploads these existing files directly; do not create a compact review
bundle:

- formal generation `results.jsonl`;
- formal `core_questions.jsonl`;
- GLM evaluation results and corrected questions.

Require GPT-5.5 High to return structured JSONL keyed by `question_id`, with a
short `verdict_reason`. This is a required second-model review for T-023, not
human review and not part of the reproducible automatic metric. Save its
returned file as an external review artifact.

T-023 is complete when the reproducible GLM evaluation and the GPT web review
both cover all 36 records, all pipeline errors remain explicit, and GLM/GPT
disagreements are inspectable. Report the GPT review separately from the GLM
automatic metrics.

### Second-Model Result (2026-07-02)

GPT-5.5 High returned 36 unique, sorted JSONL records and preserved
`qst_0190` as `generation_format_failure`. The raw response is stored unchanged
at:

```text
outputs/enterprise_rag/evaluation/formal_glm52_v1/gpt55_web_review/results.jsonl
```

Its SHA-256 is
`cedb855d78213dcd5369bc96f3eeddb08e998c3b3cd6c5b24c578952284ad509`.
The review covers all 49 generation citations exactly once.

```text
GPT answer correctness             44.44% (16/36)
GPT mean completeness              54.53%
GLM/GPT correctness agreement      97.22% (35/36)
exact completeness agreement       75.00% (27/36)
supported citations                89.80% (44/49)
substantive disagreement records        6
```

The six explicit disagreements have three meanings:

- `qst_0013`, `qst_0118`, `qst_0248`, and `qst_0259` keep the same correctness
  verdict but receive higher completeness from GPT.
- `qst_0128` is the only correctness disagreement. GPT rejects the mixture of
  conflicting business-hours policies that GLM accepted.
- `qst_0338` is incorrect under both judges, but GPT lowers completeness from
  GLM's `100%` to `67%` because the rollout coordination contact is missing.

The 44/49 citation-support result does not imply high answer correctness. Many
wrong answers faithfully cite a wrong-version, near-duplicate, or otherwise
mis-scoped document. The five unsupported citation judgments occur across
`qst_0035`, `qst_0128`, `qst_0327`, and `qst_0338`.

The raw output contains one schema-quality issue: GPT wrote
`gold_correction_justified=true` for ten questions where GLM attempted no
correction, although the prompt required `null`. Preserve the raw file, ignore
those ten values, and interpret this field only for corrected `qst_0128` and
`qst_0248`. Do not aggregate `unsupported_answer_claims` as hallucination rate;
the field mixes unsupported assertions with omitted answer facts.

### Targeted Bad-Case Findings

Semantic evidence narrows sharply across the pipeline:

```text
15 questions -> Dense gold document 8 -> reranked gold document 7
             -> cited gold document 5 -> correct answer 3
```

- Seven Semantic questions miss the gold document in Dense top 20.
- `qst_0221` has a Dense candidate but loses it during reranking.
- `qst_0210` and `qst_0236` retain a gold document but not the answer-bearing
  chunk.
- `qst_0248` and `qst_0259` cite a gold document but remain incorrect.
- BM25 recovers two Dense misses (`qst_0222`, `qst_0234`), making a
  Dense/BM25 candidate union a bounded follow-up hypothesis.

The five positive-recall incorrect cases further separate document recall from
usable evidence: `qst_0117` and `qst_0338` miss adjacent answer chunks;
`qst_0259` follows a conflicting near-duplicate while answer-bearing gold
chunks are absent; `qst_0327` retrieves the right document but not its exact
path chunk; and `qst_0248` remains sensitive to corrected-gold interpretation.
Neighbor expansion and document-local secondary retrieval are therefore more
direct follow-up experiments than changing chunk size or rebuilding embeddings.

All T-023 completion conditions are now met. Its automatic GLM result and GPT
second-model result remain separately labeled.

## Test Plan

- Fake GLM stream with interleaved reasoning and final content; verify only
  final content reaches the parser.
- Empty content, provider exception, malformed JSON, and official retry
  exhaustion.
- Correctness and fact validation parsing.
- Two-of-three document consensus and corrected gold regeneration.
- Original and corrected labels remain simultaneously inspectable.
- Input builder rejects missing or duplicate IDs and derives cited document IDs
  without using all context documents.
- `qst_0190` is always included and forced to zero.
- Aggregates retain the full 36-question denominator.
- End-to-end fake five-question smoke.
- Complete repository tests and `git diff --check`.

## Assumptions and Gates

- Pure Confluence V1 contains 64 questions: 36 core and 28 expanded.
- The additional 50 questions that also mention Confluence require unindexed
  sources and remain outside V1.
- GLM-5.2 is independent from the Qwen3.6 Plus answer generator.
- Internal reasoning streams are discarded; final judge verdict reasons are
  retained.
- `docs/DATASET.md` remains outside the first checkpoint commit as requested.
- Commit the immutable upstream snapshot with the offline evaluator
  implementation checkpoint, not with the T-007 closure checkpoint.
- Paid smoke and full GLM evaluations require separate explicit approval after
  their offline dependencies pass.
- Generated outputs, source caches, and judge traces remain Git ignored; Git
  contains only code, tests, prompts, and result documentation.
