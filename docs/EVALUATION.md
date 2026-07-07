# Evaluation

## Goal

Evaluation should identify whether failures come from corpus coverage,
chunking, retrieval, generation, or citations. Every aggregate metric must be
traceable to inspectable per-question artifacts.

## Current Mini Retrieval Evaluation

The selected EnterpriseRAG questions currently provide expected document IDs,
not gold chunk IDs. The first baseline therefore evaluates:

- document recall@1, @3, @5, and @10;
- first relevant document rank and MRR;
- retrieved chunk and document IDs;
- retrieval latency;
- question type breakdown;
- manually reviewed misses.

Chunk-level recall should not be claimed until chunk labels are reviewed.

Retrieval schema v1 uses metrics that retain their meaning for both single-
and multi-gold questions:

- document hit at k;
- fraction of expected documents recalled at k;
- whether all expected documents were found at k;
- number of retrieved chunks belonging to expected documents;
- first relevant rank and reciprocal rank.

`k` refers to ranked chunks. Repeated chunks from one document do not increase
document recall, but they are all counted by `gold_chunk_hits_at_k`. The ranked
candidate list itself is never deduplicated or backfilled.

`document_recall_at_k` is gold document recall: the expected document IDs are
the benchmark's gold document IDs. It is a candidate-coverage signal, not proof
that a retrieved chunk contains the answer evidence. `gold_chunk_hits_at_k`
records concentration on gold documents as a secondary diagnostic and is not
treated as evidence recall.

## V1 Evaluation Stages

The core comparison uses 36 Confluence-only questions with one expected
document. It selects BM25, Dense, Hybrid, and reranking behavior.

The expanded stage later includes every question in the pinned revision whose
`source_types` is exactly Confluence. It adds multi-document, constrained,
project-related, conflicting, completeness, and no-gold behavior where
available. Mixed-source questions remain outside V1.

All expanded questions receive retrieval artifacts and, after the core answer
workflow is stable, generated answer artifacts. Results are reported by
question type and separately from the core set.

## Answer and Citation Evaluation

Evaluate all 36 core questions with two separately reported tracks.

The reproducible automatic track uses the evaluator from EnterpriseRAG-Bench
commit `56ba6a62cb66bf0a68ff995b1c423680980bf70a` with GLM-5.2 as an independent
Chat Completions judge. It preserves the official correctness, answer-fact
completeness, document recall, invalid-extra-document, three-run consensus, and
complete document-correction behavior. Preserve both original and corrected
gold labels. Name this result **EnterpriseRAG-Bench v1 rubric / GLM-5.2
judge**; it is not an official leaderboard score.

The automatic track covers:

- answer correctness and answer-fact completeness;
- corrected and original-gold document recall;
- invalid extra documents;
- citation validity: cited IDs exist in retrieved context;
- citation document hit: cited chunks belong to expected documents;
- retrieval, reranking, generation, and total latency.

`qst_0190` remains a generation-format failure. It is never repaired or dropped:
its answer metrics are fixed at zero and it remains in the 36-question
denominator.

The second track uses GPT-5.5 High in the web application to review answer
quality and whether cited chunks support answer claims. It covers all 36
records and preserves disagreements with GLM. This is second-model review, not
human evaluation and not part of the reproducible automatic metric. The core
review completed on 2026-07-02.

### Formal Answer-Evaluation Smoke

The fixed five-question GLM-5.2 smoke passed its integration gate on
2026-07-02. All five records remained in the denominator, 24 judge traces
completed without errors, and `qst_0190` was forced to zero without a judge
call. No internal reasoning was persisted.

```text
                              Correct   Completeness   Document recall
qst_0011                        yes        100.00%          100.00%
qst_0013                        yes         60.00%          100.00%
qst_0016                         no          0.00%            0.00%
qst_0183                        yes         83.33%          100.00%
qst_0190                         no          0.00%            0.00%

selected-sample aggregate       60.00%      48.67%           60.00%
```

This sample deliberately covers easy, multi-fact, distractor, complex, and
pipeline-failure behavior. Its aggregate is not the formal quality estimate;
that requires the complete 36-question run.

### Formal Answer-Evaluation Result

The complete core evaluation finished on 2026-07-02 with all 36 questions in
the denominator:

| Type | Count | Correctness | Completeness | Document recall |
| --- | ---: | ---: | ---: | ---: |
| Basic | 19 | 73.68% | 68.83% | 78.95% |
| Semantic | 15 | 20.00% | 25.49% | 33.33% |
| Intra-document reasoning | 2 | 0.00% | 75.00% | 100.00% |
| **Overall** | **36** | **47.22%** | **51.11%** | **61.11%** |

Mean invalid extra documents is `0.44`; the derived
correctness-completeness product is `24.14%`. Two questions were corrected and
`qst_0190` remained an explicit zero-scored pipeline failure. The run produced
202 error-free judge traces, all first-attempt responses, with no persisted
internal reasoning.

All 17 correct answers have positive document recall. Fourteen zero-recall
questions are incorrect, while five positive-recall questions remain wrong.
The latter group (`qst_0117`, `qst_0248`, `qst_0259`, `qst_0327`, and
`qst_0338`) separates document coverage from generation/evidence-selection
quality and is examined in the second-model and targeted analyses below.

This result is labeled **EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge**. It is
not an official leaderboard score and remains separate from the GPT-5.5 High
second-model review below.

### GPT-5.5 High Second-Model Review

The web review returned 36 unique, sorted records and preserved the explicit
`qst_0190` generation-format failure. Its raw artifact is stored at:

```text
outputs/enterprise_rag/evaluation/formal_glm52_v1/gpt55_web_review/results.jsonl
```

The artifact SHA-256 is
`cedb855d78213dcd5369bc96f3eeddb08e998c3b3cd6c5b24c578952284ad509`.
Every one of the 49 generated `cited_chunk_ids` has exactly one corresponding
review entry.

| Review measure | Result |
| --- | ---: |
| GPT answer correctness | 44.44% (16/36) |
| GPT mean completeness | 54.53% |
| GLM/GPT correctness agreement | 97.22% (35/36) |
| Exact completeness agreement | 75.00% (27/36) |
| Supported citations | 89.80% (44/49) |
| Explicit substantive disagreements | 6/36 |

The only correctness disagreement is `qst_0128`: GLM accepts an answer that
mixes several business-hours policies, while GPT rejects it as materially
conflicting and incomplete. Both judges reject `qst_0338`; its disagreement is
that GLM assigns `100%` completeness despite the missing rollout coordination
contact. The other four explicit disagreements (`qst_0013`, `qst_0118`,
`qst_0248`, and `qst_0259`) are completeness calibration differences. Across
all questions, GPT mean completeness is `3.41` percentage points higher than
GLM.

Citation support is a faithfulness check, not an answer-correctness metric. A
chunk may support an answer copied from the wrong or conflicting document. The
five unsupported citation judgments occur in `qst_0035`, `qst_0128`,
`qst_0327`, and `qst_0338`.

Two raw review fields require caution. GPT set `gold_correction_justified=true`
for ten questions where GLM attempted no correction, contrary to the review
schema; only the values for the actually corrected `qst_0128` and `qst_0248`
are interpretable. `unsupported_answer_claims` also mixes unsupported positive
claims with omitted facts, so it is not reported as a hallucination rate. The
raw artifact remains unchanged.

### Targeted Semantic and Chunk-Level Analysis

The 15 Semantic questions show the following evidence funnel:

```text
15 Semantic questions
-> Dense top 20 contains a gold document: 8
-> Reranked top 5 contains a gold document: 7
-> Generated answer cites a gold document: 5
-> Final answer is correct: 3
```

Seven questions are Dense candidate-pool misses, `qst_0221` loses its gold
document during reranking, and `qst_0210` plus `qst_0236` retain a gold document
without retaining an answer-bearing chunk. `qst_0248` and `qst_0259` cite a
gold document but remain wrong. BM25 separately recovers `qst_0222` and
`qst_0234`, so a Dense/BM25 candidate union could raise Semantic candidate
document coverage from 8/15 to 10/15 before reranking; this is a hypothesis,
not a completed reranking experiment.

The five positive-document-recall but incorrect answers are mostly chunk-level
evidence failures:

- `qst_0117`: the cited continuation chunk omits the adjacent Alpha milestone
  definition.
- `qst_0248`: the answer covers most approval roles, while the corrected-gold
  committee requirement remains a judge-sensitive boundary.
- `qst_0259`: a conflicting near-duplicate outranks the gold answer-bearing
  chunks and adds `checksums.sha256` as mandatory.
- `qst_0327`: several chunks from the gold document are present, but the exact
  Confluence path chunk is absent.
- `qst_0338`: the owner chunk is present, but the adjacent contact-channel
  chunk is absent; GLM's completeness facts also miss this requirement.

These cases support bounded neighbor expansion and document-local secondary
search as future experiments. They do not yet justify changing chunk size or
rebuilding the embedding index.

For the expanded set, automatic evaluation covers all answers. The second-model
review scope is decided after the 36-question core workflow is complete.

## Artifact Direction

```json
{
  "schema_version": "enterprise_retrieval_v1",
  "question": {
    "id": "qst_0011",
    "text": "Question",
    "type": "basic",
    "expected_doc_ids": ["dsid_x"]
  },
  "run": {
    "retriever": "bm25",
    "top_k": 10
  },
  "retrieved_passages": [],
  "metrics": {
    "document_hit_at_5": true,
    "document_recall_at_5": 0.5,
    "all_expected_documents_hit_at_5": false,
    "gold_chunk_hits_at_5": 2,
    "first_relevant_rank": 2,
    "reciprocal_rank": 0.5
  },
  "latency_ms": 0,
  "error": null
}
```

Retrieved passage records must preserve `passage_id`, `doc_id`, title, text,
complete passage metadata, retrieval score, rank, and retriever metadata.

Aggregate summaries report `document_hit_rate_at_k`,
`mean_document_recall_at_k`, and
`all_expected_documents_hit_rate_at_k`, plus
`mean_gold_chunk_hits_at_k` as a diagnostic. Repeated chunks from one document
count once toward document recall and individually toward gold chunk hits.

The original mini BM25/Dense v0 artifacts used a boolean field named
`document_recall_at_k`. They are retained unchanged. The v1 artifacts were
created offline from their saved rankings:

```bash
conda run -n LLM python \
  -m enterprise_rag.runners.migrate_retrieval_artifacts
```

This migration does not run retrieval or call embedding/reranking APIs.

## Bad-case Categories

- `corpus_missing`
- `chunking_issue`
- `retrieval_miss`
- `ranking_issue`
- `generation_error`
- `citation_invalid`
- `citation_unsupported`
- `ambiguous_question`
- `latency_issue`

The 25-question mini set remains an implementation checkpoint. Formal work
uses the 36-question core set first, then answers and evaluates the complete
Confluence-only question set from the pinned revision.

## Formal BM25 Baseline

The formal local baseline runs BM25 over all 68,625 Chunking V1 passages and
the 36 core questions. It returns the original top 20 chunks without
document-level deduplication or backfilling.

```text
gold document recall@1    0.2778
gold document recall@3    0.4167
gold document recall@5    0.4167
gold document recall@10   0.4444
gold document recall@20   0.5000
mean gold chunk hits@20   0.6111
```

All 36 questions completed without errors. At top 20, 18 questions had no gold
chunk, 15 had one, two had two, and one had three. The misses were checked only
for artifact integrity; this run does not label answer-bearing chunks or claim
evidence recall.

Artifacts:

```text
outputs/enterprise_rag/retrieval/formal_bm25_v1/results.jsonl
outputs/enterprise_rag/retrieval/formal_bm25_v1/summary.json
```

## BM25 Mini Baseline

The first local baseline runs BM25 over 1036 chunks from 75 documents:

```text
R@1   0.60
R@3   0.76
R@5   0.76
R@10  0.88
MRR   0.6924
```

Artifacts:

```text
outputs/enterprise_rag/retrieval/bm25_v1/results.jsonl
outputs/enterprise_rag/retrieval/bm25_v1/summary.json
```

The three R@10 misses are semantic questions. Manual inspection found the gold
content in the corpus but substantial vocabulary differences between query and
document, motivating a controlled dense retrieval comparison.

## Dense v4 Mini Baseline

The controlled dense comparison uses the same questions, chunks, top-k values,
and document-level metrics:

```text
                              BM25      Dense v4
R@1                           0.60      0.76
R@3                           0.76      0.92
R@5                           0.76      0.92
R@10                          0.88      1.00
MRR                           0.6924    0.8428
mean query latency            ~5 ms     ~251 ms
```

Dense uses DashScope `text-embedding-v4` at 1024 dimensions. Its corpus
embedding cache is stored under `outputs/enterprise_rag/embedding_cache/`.

Artifacts:

```text
outputs/enterprise_rag/retrieval/dense_text_embedding_v4_d1024_v1/results.jsonl
outputs/enterprise_rag/retrieval/dense_text_embedding_v4_d1024_v1/summary.json
outputs/enterprise_rag/retrieval/dense_text_embedding_v4_d1024_v1/comparison_vs_bm25.json
```

Dense recovered all three BM25 R@10 misses. It was not uniformly better at
every rank: `qst_0190` and `qst_0197` moved from the BM25 top 3 to dense ranks 9
and 8 because semantically similar documents crowded the result list. This
supports evaluating hybrid retrieval or reranking rather than replacing BM25
without comparison.

## Hybrid Mini Checkpoint

The fixed Hybrid run combines BM25 and Dense with weighted reciprocal-rank
fusion:

```text
BM25 candidate top 20
Dense candidate top 20
weights [0.5, 0.5]
RRF c=60
final top 10
```

The existing Dense corpus cache was reused. The run embedded 25 queries but did
not re-embed the 1,036 corpus passages.

```text
                              BM25      Dense v4   Hybrid
R@1                           0.60      0.76       0.80
R@3                           0.76      0.92       0.88
R@5                           0.76      0.92       1.00
R@10                          0.88      1.00       1.00
MRR                           0.6924    0.8428     0.8593
mean query latency            ~5 ms     ~251 ms    ~262 ms
```

Compared with Dense, Hybrid moved `qst_0190` from rank 9 to rank 2 and
`qst_0197` from rank 8 to rank 1. It also introduced ranking tradeoffs:
`qst_0234` moved from rank 1 to rank 4, while `qst_0216` and `qst_0221` moved
from rank 2 to rank 5. Hybrid therefore improved R@5 and MRR on this fixture but
was not uniformly better at every cutoff.

Ranking overlap is preserved in both comparison artifacts. Low passage overlap
must be interpreted with document overlap: for `qst_0222`, Dense and Hybrid
shared no top-five chunk IDs but both ranked the same gold document first.

Artifacts:

```text
outputs/enterprise_rag/retrieval/hybrid_rrf_bm25_dense_v1/results.jsonl
outputs/enterprise_rag/retrieval/hybrid_rrf_bm25_dense_v1/summary.json
outputs/enterprise_rag/retrieval/hybrid_rrf_bm25_dense_v1/comparison_vs_bm25.json
outputs/enterprise_rag/retrieval/hybrid_rrf_bm25_dense_v1/comparison_vs_dense.json
```

This is implementation evidence over 75 documents, not the formal retriever
selection. No alternate weights, candidate depths, or RRF constants were
tuned.

## Formal First-Stage Comparison

The 2026-06-28 formal run compares all three methods over the same 36 core
questions and 68,625 chunks. Each method completed without errors and retained
exactly 20 ranked chunks per question.

```text
                              BM25      Dense      Hybrid
mean document recall@20       0.5000    0.7778     0.7222
Basic                         0.6316    0.9474     0.8947
Semantic                      0.3333    0.5333     0.4667
Intra-document reasoning      0.5000    1.0000     1.0000
MRR                           0.3408    0.5530     0.4506
```

Dense fixes 12 BM25 questions and regresses on 2. Hybrid fixes no Dense
question at top 20 and regresses on `qst_0128` and `qst_0221`. Dense is
therefore selected as the V1 first-stage retriever. Full evidence is documented
in `T-022_FORMAL_RETRIEVER_SELECTION.md`.

## Formal Reranking Smoke

The five-question Qwen3 Reranker smoke reused the frozen Dense top-20 artifacts
and returned a final top five without rerunning retrieval. All five requests
succeeded. Two deliberately selected low-rank gold candidates moved into the
final list, while three initial hits were preserved:

```text
initial Dense recall@5       0.60
reranked recall@5            1.00
fixed questions              qst_0128, qst_0210
regressed questions          none
total tokens                 23,747
mean rerank latency          ~438 ms
```

Because the sample was selected for integration coverage and every candidate
pool contained gold, these figures are not the final reranking estimate. The
36-question run remains the decision evidence for T-010.

## Formal Reranking Result

The complete Qwen3 Reranker run processed all 36 frozen Dense top-20 candidate
pools without errors:

```text
                              Dense top 5    Reranked top 5
mean document recall@5        0.6389         0.7500
MRR                           0.5380         0.6829
fixed questions               -              4
regressed questions           -              0
```

The fixed questions are `qst_0040`, `qst_0128`, `qst_0210`, and `qst_0248`.
Eight questions remain candidate-pool misses, while `qst_0221` is the only
question whose gold document was available in the Dense top 20 but remained
outside the reranked top five.

All 36 records preserve request ID and token usage. The run used 169,474
tokens, with mean rerank latency of about 382 ms. Same-document concentration
remains visible: 22 final lists contain repeated document IDs, and one list
contains five chunks from the same document. These chunks are not
deduplicated or interpreted as independently verified answer evidence.
