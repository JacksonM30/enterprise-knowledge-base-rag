# Portfolio Positioning

## Project Position

Present this project as an **inspectable enterprise knowledge-base RAG backend
prototype**, not as a production-ready enterprise RAG platform.

The project focuses on reproducible corpus construction, retrieval comparison,
evidence-preserving generation, and layered evaluation over a realistic
Confluence corpus. It does not currently implement document synchronization,
ACL filtering, multi-tenancy, uploads, or a serving API.

## Implemented Evidence

- Pinned and materialized 5,189 EnterpriseRAG-Bench Confluence documents.
- Produced 68,625 chunks with stable IDs, metadata, source offsets, and hashes.
- Compared BM25, Chroma Dense, and Hybrid retrieval on a fixed 36-question
  single-gold core set.
- Selected Dense retrieval based on document-level recall@20: BM25 `50.00%`,
  Dense `77.78%`, Hybrid `72.22%`.
- Improved document-level recall@5 from `63.89%` to `75.00%` with Qwen3
  reranking.
- Generated Qwen3.6 Plus answers with explicit `cited_chunk_ids`.
- Completed a separate GPT-5.5 High review: GLM/GPT correctness agreement
  `35/36`, with `44/49` generated citations judged supported.
- Evaluated all 36 answers with the pinned EnterpriseRAG-Bench v1 rubric and an
  independent GLM-5.2 judge; the resulting correctness `47.22%` is treated as a
  limitation and diagnostic signal rather than the headline claim.

These automatic results are not official leaderboard scores. The primary
label is **EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge**; GPT-5.5 is a
separately reported second-model audit.

## Engineering Story

The strongest project story is not API integration. It is the end-to-end
evidence chain:

```text
raw Confluence text
-> versioned manifest and chunks
-> BM25 / Dense / Hybrid comparison
-> selected Dense top 20
-> Qwen3 reranking top 5
-> grounded answer generation
-> chunk citations
-> automatic rubric evaluation
-> second-model citation review
-> targeted bad-case analysis
```

The main technical finding is that retrieving a gold document does not imply
retrieving the answer-bearing chunk. Semantic failures occur at multiple
stages: candidate-pool misses, reranker losses, missing local evidence, and
conflicting near-duplicate documents. This motivates future candidate-union,
neighbor-expansion, and document-local retrieval experiments without claiming
that those approaches are already implemented.

## Interview Pitch

> I built an inspectable RAG backend prototype for enterprise knowledge-base
> search. It processes 5,189 Confluence documents into 68,625 provenance-aware
> chunks, compares BM25, persistent Chroma Dense, and Hybrid retrieval, and
> applies Qwen3 reranking before grounded answer generation. I preserved every
> retrieval, prompt, answer, and citation artifact, evaluated the system with a
> pinned benchmark rubric and an independent judge, and used bad-case analysis
> to separate document recall from answer-bearing evidence coverage.

## Resume Bullets

- Built a reproducible enterprise knowledge-base RAG pipeline over 5,189
  Confluence documents and 68,625 provenance-preserving chunks using Chroma
  Dense retrieval, BM25/Hybrid baselines, and Qwen3 reranking.
- Benchmarked retrieval methods on a fixed QA set and selected Dense retrieval
  based on document-level recall@20, improving final document-level recall@5
  from `63.89%` to `75.00%` after reranking.
- Implemented grounded answer generation with chunk citations and layered
  GLM/GPT evaluation to diagnose candidate recall, wrong-chunk, conflicting
  document, and citation-support failure modes.

## GitHub Description

Inspectable enterprise knowledge-base RAG with Chroma retrieval, Qwen
reranking, grounded citations, and layered evaluation.

## How to Discuss the Low Answer Score

Do not lead with the `47.22%` answer correctness result. If asked about quality,
explain that the score exposed the next engineering bottleneck: document-level
retrieval is not enough when the answer-bearing chunk is missing, incomplete, or
conflicts with nearby documents. The project is strongest when framed as a
measured RAG system with inspectable failures, not as a finished high-accuracy
chat product.

## Portfolio Direction

The first public release should prioritize README clarity, GitHub readiness,
and resume wording. The highest-value next engineering addition is the read-only
FastAPI in T-025. It converts the completed offline pipeline into a callable
backend with `/health`, `/chat`, `/sources/{chunk_id}`, and `/eval` while
preserving the fixed corpus and index.

The remaining 28 Confluence-only questions are mostly multi-document and need
a different context and evaluation protocol. T-024/T-027 may be presented as a
future multi-document extension instead of being required for the first
internship-facing portfolio version.

## Claim Boundaries

Do not claim:

- production-ready enterprise RAG;
- complete EnterpriseRAG-Bench coverage;
- support for uploads, synchronization, ACLs, or source types beyond
  Confluence;
- official leaderboard results;
- that citation support proves answer correctness;
- that planned retrieval improvements or FastAPI endpoints are implemented.

Before a fuller portfolio release, update `ARCHITECTURE.md` and add demo
evidence after FastAPI is implemented. The current README already reflects the
completed generation, Chroma, and evaluation work.
