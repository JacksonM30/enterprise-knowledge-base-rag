# T-022: Formal First-Stage Retriever Selection

## Purpose

Compare BM25, Dense, and Hybrid over the same 36 core questions and original
top-20 chunk candidates, then select the V1 first-stage retriever.

## Fixed Setup

- corpus: 68,625 formal Confluence chunks
- questions: 36 core questions
- Dense: existing `text-embedding-v4`, 1024-dimensional Chroma index
- Hybrid components: BM25 top 20 and Dense top 20
- Hybrid fusion: weighted RRF, weights `[0.5, 0.5]`, `c=60`
- final candidate depth: 20 chunks
- headline metric: mean document recall at 20

Hybrid fusion is chunk-level. It deduplicates the same chunk ID across its two
components but does not deduplicate chunks by document ID.

## Run Result

All three methods completed all 36 questions without errors, and every result
contains exactly 20 candidates.

| Retriever | Overall | Basic | Semantic | Intra-document reasoning | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.5000 | 0.6316 | 0.3333 | 0.5000 | 0.3408 |
| Dense | 0.7778 | 0.9474 | 0.5333 | 1.0000 | 0.5530 |
| Hybrid | 0.7222 | 0.8947 | 0.4667 | 1.0000 | 0.4506 |

The table reports mean document recall at 20 except for the final MRR column.
MRR remains diagnostic and is not the selection metric.

Against BM25, Dense fixes 12 questions and regresses on 2. Hybrid fixes 10 and
regresses on 2. Against Dense, Hybrid fixes no question and regresses on
`qst_0128` and `qst_0221` at the selected cutoff.

Dense is selected as the V1 first-stage retriever. It has the highest headline
metric, and Hybrid does not fix any Dense top-20 miss while regressing on two
questions. Reranking will therefore evaluate only the frozen Dense top 20.

## Artifacts

```text
outputs/enterprise_rag/retrieval/formal_bm25_v1/
outputs/enterprise_rag/retrieval/formal_dense_text_embedding_v4_d1024_v1/
outputs/enterprise_rag/retrieval/formal_hybrid_rrf_bm25_dense_v1/
```

The Dense directory contains `comparison_vs_bm25.json`. The Hybrid directory
contains comparisons against both BM25 and Dense. Per-question results retain
the original ranked chunks, scores, metadata, and fixed/regressed evidence.

## Decision

T-022 is complete. The next gate is T-010: rerank the frozen Dense top-20
candidates to a final top five with Qwen3 Reranker.
