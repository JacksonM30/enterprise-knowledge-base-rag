# Roadmap

## Current Focus

Build an internship-facing enterprise knowledge-base RAG system around a small,
inspectable EnterpriseRAG-Bench corpus.

Completed foundation:

- Confluence-first selection of 25 questions.
- Local corpus with 25 gold documents and 50 distractors.
- Manifest-based document identity.
- `chunks.jsonl` with stable chunk IDs and metadata.
- Generic retrieval DTO plus BM25, dense, hybrid, and reranking components.
- Removal and external archival of the submitted scientific benchmark project.

Immediate focus:

```text
chunks.jsonl -> retrieval artifact -> retrieval evaluation
```

## Milestone 1: Retrieval Baseline

- Run BM25 over the complete mini corpus.
- Add in-memory dense retrieval using the same Passage input.
- Record question, gold document IDs, retrieved chunks/documents, rank, score,
  and latency.
- Calculate document-level recall@k before chunk-level labels exist.
- Inspect bad cases before tuning chunk size or overlap.

## Milestone 2: Answer and Citation Loop

- Add a general enterprise QA prompt.
- Generate answers from retrieved chunks.
- Require cited chunk IDs copied from retrieved context.
- Save answer, citations, source chunks, model metadata, and latency.
- Manually inspect 3-5 examples before larger API runs.

## Milestone 3: Persistence and API

- Add Chroma after the in-memory retrieval artifact works.
- Persist chunk text, embeddings, and metadata under an ignored index path.
- Verify index reload without re-embedding the corpus.
- Add thin FastAPI endpoints for indexing, chat, sources, and evaluation.

## Milestone 4: Evaluation and Portfolio

- Freeze a reviewed 50-100 item QA set after the pipeline stabilizes.
- Track retrieval recall@k, answer correctness, citation validity/hit rate, and
  latency.
- Classify bad cases by chunking, retrieval, generation, citation, corpus, or
  question quality.
- Add an architecture diagram, demo screenshots, and concise README examples.

## Deferred

- Full EnterpriseRAG ingestion.
- Slack, email, meeting, CRM, PDF, Word, and arbitrary upload sources.
- Query rewrite, multi-query, and decomposition.
- Frontend UI.
- Incremental index synchronization and access-control filtering.

## Decisions

- Raw `.txt` or `.md` files are the first source of truth.
- EnterpriseRAG-Bench Confluence is the first public enterprise corpus.
- `chunks.jsonl` is the handoff between chunking and retrieval.
- `Passage` is source-agnostic and carries complete chunk metadata.
- Chroma is the first persistence candidate, but retrieval quality is validated
  in memory first.
- Expensive API calls and evaluation claims require explicit inspection.
- The old scientific RAG project is archived at
  `../../scientific-rag-evaluation-archive-2026-06-18/` and is not part of this
  repository's compatibility surface.
