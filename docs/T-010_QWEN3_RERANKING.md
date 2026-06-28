# T-010: Qwen3 Reranking

## Purpose

Test whether Qwen3 Reranker improves the final top five drawn from the selected
Dense top-20 candidate pool. T-010 does not run retrieval again and does not
change which 20 chunks were available to the second stage.

## Frozen Input

The source is the T-022 Dense artifact:

```text
outputs/enterprise_rag/retrieval/formal_dense_text_embedding_v4_d1024_v1/results.jsonl
```

Each question already contains the exact ranked 20 chunks returned by Chroma,
including chunk text, title, metadata, Dense distance, and original rank. The
runner restores these records into `RetrievalResult` objects and verifies:

- the run is the formal Dense run over 36 questions and 68,625 chunks;
- all source questions succeeded;
- every question has exactly 20 candidates with ranks 1 through 20;
- the embedding model and dimensions match the formal index identity;
- the target output directory does not already exist.

This design is important because rerunning Dense could create a different
candidate pool. Reusing the artifact makes the experiment answer only one
question: given the same 20 chunks, does reranking choose a better five?

## What One Rerank Call Does

For one question, the runner sends Qwen3 Reranker:

```text
query: the original question
documents: 20 strings formatted as "Title: {title}\n\n{chunk text}"
top_n: 5
instruction: retrieve passages containing evidence needed to answer the question
```

The API returns candidate indexes and relevance scores. Candidate indexes are
mapped back to the original chunk objects, so the output keeps the source
chunk ID, document ID, Dense rank, Dense score, and complete metadata. No
document-level deduplication or result backfilling occurs.

The artifact preserves three views:

1. **Candidate pool:** Dense top 20. Its recall@20 is the upper bound; the
   reranker cannot recover a gold document absent from this list.
2. **Initial top five:** the first five Dense chunks before reranking.
3. **Reranked top five:** Qwen3's selected five from the same pool.

Reranker improvement is measured by comparing views 2 and 3 at the same
cutoff. Comparing Dense recall@20 directly with reranked recall@5 would be an
invalid comparison because the list sizes differ.

## Smoke Run

Smoke is a five-request integration check before spending on all 36 questions:

| Question | Type | Initial gold rank | Why included |
| --- | --- | ---: | --- |
| `qst_0011` | Basic | 1 | Check that reranking preserves an easy correct result. |
| `qst_0128` | Basic | 12 | Check whether a low candidate can be promoted into top five. |
| `qst_0210` | Semantic | 7 | Test semantic promotion just outside the final cutoff. |
| `qst_0236` | Semantic | 5 | Test behavior exactly at the top-five boundary. |
| `qst_0327` | Intra-document reasoning | 1 | Cover the reasoning question type and detect regression. |

The smoke command is:

```sh
conda run -n LLM python -m enterprise_rag.runners.run_formal_reranking \
  --mode smoke
```

The output directory is:

```text
outputs/enterprise_rag/reranking/formal_dense_qwen3_rerank_smoke_v1/
```

After the run, inspect all five records rather than only the aggregate score:

- exactly 20 initial candidates and five reranked results;
- every reranked chunk maps to one original candidate index;
- original and new ranks and scores are preserved;
- request ID, usage and latency are recorded when returned;
- low-rank gold chunks move as expected without losing both rank-1 controls;
- failures have an empty reranked list and explicit error, never fallback.

Smoke is not used as the final quality estimate. It validates the request,
mapping, artifact, and metric path before the complete run.

### Smoke Result

The approved smoke run completed on 2026-06-28 with five successful requests
and no errors. Every record preserved 20 candidates, returned exactly five
mapped results, and included request ID, token usage, latency, and relevance
scores.

| Question | Initial gold rank | Reranked gold rank | Outcome |
| --- | ---: | ---: | --- |
| `qst_0011` | 1 | 1 | preserved hit |
| `qst_0128` | 12 | 1 | fixed |
| `qst_0210` | 7 | 1 | fixed |
| `qst_0236` | 5 | 1 | preserved hit |
| `qst_0327` | 1 | 1 | preserved hit |

Across this deliberately selected sample, mean document recall@5 moved from
`0.60` to `1.00`, and MRR moved from `0.44` to `1.00`. The five calls used
23,747 tokens. Mean rerank latency was about 438 ms and the maximum was about
496 ms.

This is a positive integration signal, not a final quality claim. All five
candidate pools contained gold by design, and two questions were deliberately
chosen because their gold chunks sat below the initial top-five cutoff.

## Full Run Result

The separately approved full run completed all 36 questions on 2026-06-28
without errors. Every request preserved 20 initial candidates, returned five
mapped results, and included request ID and token usage.

| Metric | Dense top five | Reranked top five |
| --- | ---: | ---: |
| Mean document recall@5 | 0.6389 | 0.7500 |
| MRR | 0.5380 | 0.6829 |

Reranking fixed four questions and regressed on none:

| Question | Initial gold rank | Reranked gold rank |
| --- | ---: | ---: |
| `qst_0040` | 8 | 1 |
| `qst_0128` | 12 | 1 |
| `qst_0210` | 7 | 1 |
| `qst_0248` | 10 | 4 |

By question type, recall@5 changed as follows:

| Type | Dense | Reranked |
| --- | ---: | ---: |
| Basic | 0.8421 | 0.9474 |
| Semantic | 0.3333 | 0.4667 |
| Intra-document reasoning | 1.0000 | 1.0000 |

Eight questions were candidate-pool misses and therefore impossible for the
reranker to fix. `qst_0221` was the only remaining eligible-but-missed case:
its gold document was present at Dense rank 11 but did not enter the reranked
top five.

The run used 169,474 tokens. Mean rerank latency was about 382 ms and the
maximum was about 520 ms. Twenty-two final lists contained repeated chunks
from at least one document, with a maximum concentration of five chunks from
one document. This remains a generation-context diagnostic; no chunks are
silently deduplicated.

## Evaluation Categories

- `fixed`: reranked recall@5 is higher than initial Dense recall@5.
- `regressed`: reranked recall@5 is lower.
- `candidate_pool_miss`: Dense top 20 contains no expected document; reranking
  cannot fix the question.
- `eligible_but_missed`: the candidate pool contains gold, but neither initial
  nor reranked top five includes it.
- `preserved_hit` or `preserved_partial_hit`: recall@5 is unchanged and remains
  positive.

Repeated chunks from one document are reported as concentration diagnostics.
They are not treated as multiple independent pieces of answer evidence.

## Failure Policy

Formal evaluation uses no retries, resume system, or silent fallback. A failed
question records the exception and an empty reranked result, then the runner
continues with later questions. Smoke and full outputs are separate and are
never overwritten.

## Gates

1. Offline implementation and tests complete.
2. Five paid smoke calls complete and all records inspected.
3. Complete 36-question run finished without errors.
4. T-010 is complete; the reranked top five is the fixed input to T-007.
