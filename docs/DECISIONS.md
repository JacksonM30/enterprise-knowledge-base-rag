# Decisions

This file records durable project decisions. Revisit a decision only when its
listed trigger occurs or the user explicitly reopens it.

## D-001: V1 Is Confluence-Only

Status: accepted

Decision:
- V1 uses the complete Confluence portion of EnterpriseRAG-Bench.
- Slack, Gmail, Jira, and other source types are outside V1.

Reason:
- A single source keeps corpus, chunking, questions, and evaluation
  interpretable while still providing 5,189 enterprise documents.

Revisit when:
- Confluence V1 is complete and a specific cross-source failure or product
  requirement justifies another source.

## D-002: V1 Is a Complete RAG System

Status: accepted

Decision:
- V1 includes retrieval, reranking, answer generation, chunk citations,
  evaluation, persistent indexing, a read-only API, and portfolio evidence.

Reason:
- Retrieval experiments alone do not demonstrate an end-to-end RAG workflow.

Revisit when:
- A blocking cost or dependency makes one layer infeasible and the user
  explicitly changes the delivery target.

## D-003: Use the Full Confluence Corpus

Status: accepted

Decision:
- The formal corpus uses all 5,189 Confluence documents from release `v1.0.0`.
- Results are described as Confluence-subset results, not full
  EnterpriseRAG-Bench leaderboard results.

Reason:
- The source archives are already local and the corpus is large enough to
  expose realistic retrieval competition without importing all 500K documents.

Revisit when:
- Release integrity cannot be verified or formal indexing exceeds local
  resource limits.

## D-004: Use a Core Set Before the Complete Confluence Set

Status: accepted

Decision:
- The 36 Confluence-only, single-gold questions form the core comparison set.
- The final V1 scope answers every question in the pinned question revision
  whose `source_types` is exactly Confluence.
- Remaining Confluence-only questions are added after the core loop, first for
  retrieval and then for answer generation.
- Questions requiring Confluence plus another source type remain outside V1.

Reason:
- Core questions support clean method comparison and complete human review.
  The expanded set demonstrates broader Confluence coverage but requires
  question-type-specific metrics.

Revisit when:
- Upstream question revision changes the qualifying question count or the
  project adds another source corpus.

## D-005: Separate Title from Body

Status: accepted

Decision:
- The first non-empty source line remains the document title.
- The title is removed from the body before splitting.
- Raw source files remain unchanged.

Reason:
- Full-corpus inspection found 961 title-only first chunks, which are not
  useful answer-bearing retrieval units.

Revisit when:
- A source record does not follow the documented title-first export format.

## D-006: Keep `1000/150` as the V1 Baseline

Status: accepted

Decision:
- Use recursive character splitting with `chunk_size=1000` and
  `chunk_overlap=150`.
- Do not run a broad chunk-parameter search.

Reason:
- The configuration is reproducible and already supports the working mini
  baseline. Internship value comes from failure diagnosis and system design,
  not unexplained parameter optimization.

Revisit when:
- Post-title-separation inspection or full BM25 bad cases show clear,
  repeated answer loss caused by chunk boundaries.

## D-007: Embedding Input Is a Decision Gate

Status: open

Decision needed:
- Choose `chunk_text` or `title + chunk_text` for the formal dense index.

Constraint:
- Do not begin formal full-corpus embedding until this is explicitly resolved.
- Do not infer the answer from the title/body chunking decision.

Evidence needed:
- formal chunk inspection and full-corpus BM25 bad cases;
- a small controlled comparison only if discussion identifies a real need.

## D-008: Chroma Precedes Formal Full Embedding

Status: accepted

Decision:
- Build and validate Chroma persistence before embedding the full corpus.

Reason:
- The estimated 69,883 vectors are too large for the existing JSON dump to be
  the formal index, and resumable insertion reduces repeated paid work.

Revisit when:
- Chroma proves incompatible with required metadata or local operation.

## D-009: One Formal Full-Corpus Embedding Run

Status: accepted

Decision:
- V1 budgets one approved full document-embedding build after corpus,
  chunking, embedding input, and persistence are frozen.

Reason:
- Embedding cost is small but repeated full runs add avoidable cost, time, and
  project confusion.

Revisit when:
- The formal run fails irrecoverably, or a verified defect invalidates the
  produced index.

## D-010: Rerank Only the Best Candidate Retriever

Status: accepted

Decision:
- Select the first-stage retriever by candidate document recall at 20.
- Evaluate Qwen3 reranking only on that candidate source.

Reason:
- Running reranking over BM25, Dense, and Hybrid separately adds experiment
  complexity without serving the main system-selection question.

Revisit when:
- Candidate recall is tied and per-question evidence shows materially
  different candidate pools.

## D-011: Generate and Review All 36 Core Answers

Status: accepted

Decision:
- Generate answers for all core questions.
- Use an independent LLM judge for initial scoring and manually review all 36.
- Human review is authoritative; judge/human disagreements are preserved.
- After the core workflow is stable, generate answers for all remaining
  Confluence-only questions in the pinned question revision.
- Run automatic evaluation over the expanded set and manually review
  disagreements, errors, and representative cases by question type.

Revisit when:
- API availability prevents completion or the core question revision changes.

## D-012: V1 API Is Read-Only

Status: accepted

Decision:
- Implement `/health`, `/chat`, `/sources/{chunk_id}`, and `/eval`.
- Do not implement `/upload` or a frontend.

Reason:
- Upload would require synchronization, deletion, BM25 rebuild, and index
  consistency behavior beyond the fixed-corpus V1 objective.

Revisit when:
- The fixed-corpus system is complete and upload becomes an explicit portfolio
  requirement.

## D-013: Judge Model and Rubric Remain Open

Status: open

Decision needed:
- Choose a judge model distinct from the answer-generation profile.
- Define correctness, completeness, and citation-support rubric versions.

Constraint:
- Do not claim automatic answer-quality results until the rubric and model are
  documented and human review is available.
