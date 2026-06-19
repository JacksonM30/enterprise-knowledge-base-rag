# Tasks

This is the execution-control file for Enterprise Confluence RAG V1.

- `ROADMAP.md` defines phases and gates.
- `CONFLUENCE_V1.md` preserves the complete V1 design.
- `DECISIONS.md` records accepted decisions and open decision gates.
- A task marked `Plan required: yes` must receive a focused implementation
  plan before code or paid API work begins.

## Planned

### T-015: Upgrade retrieval metrics to schema v1

Status: todo
Priority: P0
Phase: 2
Depends on: T-013
Plan required: yes

Why now:
- Existing boolean document recall works for one gold document but cannot
  correctly represent later multi-gold questions.

Done when:
- Per-question records expose document hit, document recall fraction,
  all-expected-documents hit, first relevant rank, and reciprocal rank.
- Aggregate summaries and comparison artifacts support the same metrics.
- Existing single-gold results retain equivalent meaning.
- Artifact schema migration is documented.

Do not:
- Do not add chunk-level relevance claims without reviewed chunk labels.
- Do not mix core and advanced question results.

### T-014: Run Mini Hybrid retrieval

Status: todo
Priority: P1
Phase: 2
Depends on: T-015
Plan required: yes

Why now:
- Hybrid exists as a component but has not been integrated into the artifact
  runner or evaluated over the mini corpus.

Done when:
- The runner supports BM25, Dense, and Hybrid through the same interface.
- Hybrid records RRF configuration and component provenance.
- The 25-question run is compared against both existing baselines.
- Fixed, regressed, overlapping, and divergent rankings are inspected.

Do not:
- Do not treat the 75-document result as the final retrieval choice.
- Do not run the reranker in this task.

### T-016: Pin the formal dataset and core questions

Status: todo
Priority: P0
Phase: 3
Depends on: T-013
Plan required: yes

Why now:
- Upstream question counts and files have changed over time; formal results
  require a reproducible revision.

Done when:
- EnterpriseRAG-Bench release `v1.0.0` asset URLs, sizes, and SHA256 digests
  are recorded and verified.
- The question source is downloaded or materialized under an ignored path and
  hashed.
- A deterministic config selects all 36 qualifying core questions:
  19 Basic, 15 Semantic, and 2 Intra-Document Reasoning.
- Every selected question is Confluence-only with exactly one expected
  document.

Do not:
- Do not depend on an unversioned "latest" dataset.
- Do not add advanced question types to the core selection.

### T-017: Build the full Confluence manifest

Status: todo
Priority: P0
Phase: 3
Depends on: T-016
Plan required: yes

Why now:
- The formal corpus must be inspectable before chunking, indexing, or paid
  embedding.

Done when:
- All 5,189 Confluence documents are represented.
- Manifest records preserve stable identity, title, source type, source
  location, document hash, corpus version, and upstream archive provenance.
- All 36 core gold documents are present.
- Repeated builds are deterministic.

Do not:
- Do not commit extracted source documents or generated manifests.
- Do not normalize or rewrite raw source text.

### T-018: Implement and audit Chunking V1

Status: todo
Priority: P0
Phase: 3
Depends on: T-017
Plan required: yes

Why now:
- Full-corpus inspection found 961 title-only first chunks. The formal chunk
  contract must be fixed before embedding.

Done when:
- The first non-empty title line is excluded from body splitting but retained
  as metadata.
- Recursive character splitting remains fixed at `1000/150`.
- Chunks record document hash, chunk hash, corpus version, chunker version,
  source offsets, and stable IDs.
- An audit reports counts and length distribution and confirms no empty or
  title-only chunks.
- Repeated builds produce identical IDs and hashes.
- A small human sanity review finds no systematic boundary defect.

Do not:
- Do not infer uncertain headings.
- Do not perform generic short-chunk merging.
- Do not compare many chunk-size/overlap combinations.

### T-019: Run full-corpus BM25

Status: todo
Priority: P0
Phase: 3
Depends on: T-015, T-016, T-018
Plan required: yes

Why now:
- BM25 validates the formal corpus and evaluation loop without embedding cost.

Done when:
- BM25 runs over all formal chunks and the 36 core questions.
- Artifacts preserve metrics, ranks, retrieved chunks/documents, and latency.
- Misses and suspicious hits are categorized for corpus, chunking, lexical
  mismatch, or ranking problems.
- Evidence is available for the embedding-input discussion.

Do not:
- Do not tune chunking solely to improve aggregate BM25.
- Do not begin full Dense embedding.

### T-020: Decide the embedding input contract

Status: todo
Priority: P0
Phase: 4
Depends on: T-019
Plan required: yes

Why now:
- The formal index cannot be created until the project chooses between
  `chunk_text` and `title + chunk_text`.

Done when:
- The tradeoff is documented using Chunking V1 and full BM25 bad cases.
- If evidence warrants an experiment, one bounded mini-corpus comparison is
  planned and run.
- `DECISIONS.md` records the selected template and revisit trigger.
- Cache/index identity includes the template version.

Do not:
- Do not infer the answer from title/body separation.
- Do not automatically start a paid full-corpus run.

### T-008: Add resumable Chroma persistence

Status: todo
Priority: P0
Phase: 4
Depends on: T-018, T-020
Plan required: yes

Why now:
- The estimated 69,883 vectors need a persistent index that can reload and
  resume without repeating paid corpus embedding.

Done when:
- Chroma stores `Passage.id`, indexed text, and reversibly serialized metadata.
- An index manifest records corpus, chunker, embedding template, model,
  dimensions, collection, and completion status.
- Batched insertion is idempotent and resumable.
- Reload does not embed corpus chunks again.
- Fake embeddings verify all persistence behavior.

Do not:
- Do not run the formal paid build in this task.
- Do not add server/cloud deployment, ACLs, or synchronization.

### T-021: Build the formal Dense index

Status: todo
Priority: P0
Phase: 4
Depends on: T-008
Plan required: yes

Why now:
- A frozen corpus and validated persistence layer make one controlled full
  embedding run possible.

Done when:
- The user explicitly approves the paid run.
- All formal chunks are indexed with `text-embedding-v4`, 1024 dimensions, and
  the selected input template.
- The collection is marked complete only after count and integrity checks.
- Reload and query smoke tests succeed without document re-embedding.
- Cost, runtime, failures, and resume behavior are recorded.

Do not:
- Do not silently rebuild an existing complete collection.
- Do not change corpus, chunking, model, dimensions, or template mid-run.

### T-022: Select the formal first-stage retriever

Status: todo
Priority: P0
Phase: 5
Depends on: T-021
Plan required: yes

Why now:
- BM25, Dense, and Hybrid must be compared over the same formal corpus before
  reranking and generation.

Done when:
- All three methods run over the 36 core questions.
- Results include top-k metrics, candidate recall at 20, MRR, latency, and
  fixed/regressed questions.
- One first-stage retriever is selected with a written bad-case rationale.

Do not:
- Do not select by one aggregate metric alone.
- Do not collapse mini and formal results.

### T-010: Evaluate Qwen3 reranking

Status: todo
Priority: P1
Phase: 5
Depends on: T-022
Plan required: yes

Why now:
- The candidate retriever is fixed, so reranking can answer one clear
  question: whether top-20 candidates become a better final top five.

Done when:
- Three to five paid calls are inspected before the complete run.
- All 36 core questions compare initial candidates and reranked results.
- Artifacts preserve rank changes, candidate/final metrics, latency, token
  usage, request ID, and failures.
- Regressions and candidate-pool misses are distinguished.

Do not:
- Do not rerank BM25, Dense, and Hybrid separately.
- Do not enable silent fallback in formal evaluation.

### T-007: Generate answers with chunk citations

Status: todo
Priority: P1
Phase: 6
Depends on: T-010
Plan required: yes

Why now:
- The final retrieval context is fixed and can support a reproducible answer
  loop.

Done when:
- All 36 core questions produce an answer and `cited_chunk_ids`.
- Records preserve context, retrieval/rerank trace, prompt/model version, and
  stage latency.
- Citation IDs are constrained to supplied context.
- Three to five examples are inspected before the complete paid run.

Do not:
- Do not change the retrieval pipeline during generation evaluation.
- Do not hide parse or provider failures.

### T-023: Evaluate answers and citations with two tracks

Status: todo
Priority: P1
Phase: 6
Depends on: T-007
Plan required: yes

Why now:
- Portfolio claims require evidence beyond retrieval recall.

Done when:
- A separate task decision fixes the judge model and rubric versions.
- An independent LLM judge scores correctness, answer-fact completeness, and
  citation support.
- The user manually reviews all 36 records.
- Artifacts preserve automatic scores, human scores, comments, and
  disagreements.
- Final reported claims use human-reviewed results.

Do not:
- Do not use the answer-generation profile as its own judge.
- Do not report unsupported aggregate accuracy.

### T-024: Expand retrieval to all Confluence-only questions

Status: todo
Priority: P2
Phase: 7
Depends on: T-023
Plan required: yes

Why now:
- The core single-gold loop is stable, so all remaining Confluence-only
  questions can be added without contaminating the core comparison.

Done when:
- Every question in the pinned revision whose `source_types` is exactly
  Confluence is selected and versioned.
- Questions are classified by gold-document availability and question type.
- Multi-gold recall, all-required-document, and no-gold behavior are handled
  without assigning meaningless retrieval recall.
- Results are reported separately by type and by core/expanded set.

Do not:
- Do not merge expanded scores into the core headline result.
- Do not include questions that require another source type.

### T-027: Answer all remaining Confluence-only questions

Status: todo
Priority: P2
Phase: 7
Depends on: T-023, T-024
Plan required: yes

Why now:
- The 36-question core validates the answer and citation workflow, but V1 is
  intended to answer the complete Confluence-only question set.

Done when:
- Every remaining Confluence-only question produces an answer artifact or an
  explicit provider/pipeline error.
- Gold answers, answer facts, no-gold semantics, citations, model/prompt
  versions, and latency are preserved where applicable.
- Automatic evaluation runs over all expanded records.
- Human review covers all disagreements and failures plus representative
  examples from every question type.
- Core and expanded answer results remain separately reported.

Do not:
- Do not claim complete EnterpriseRAG question coverage.
- Do not include mixed-source questions without indexing their required
  corpora.

### T-025: Add the read-only FastAPI

Status: todo
Priority: P2
Phase: 8
Depends on: T-023
Plan required: yes

Why now:
- The selected fixed pipeline can be exposed without introducing ingestion and
  synchronization behavior.

Done when:
- `/health`, `/chat`, `/sources/{chunk_id}`, and `/eval` are implemented.
- Startup validates the expected complete index manifest.
- API errors distinguish missing index, missing source, model failure, and
  invalid request.
- Swagger and curl smoke examples work.

Do not:
- Do not implement `/upload`, deletion, ACL filtering, or a frontend.

### T-026: Finish portfolio evidence

Status: todo
Priority: P2
Phase: 8
Depends on: T-025, T-027
Plan required: yes

Why now:
- The implementation and evaluation need a concise, verifiable presentation.

Done when:
- README includes setup, architecture, reproducible commands, results, claim
  boundaries, and limitations.
- Architecture and evaluation diagrams match the implemented system.
- Bad-case examples show corpus, chunking, retrieval, reranking, generation,
  and citation failures.
- Demo screenshots cover Swagger/chat, sources, and evaluation artifacts.

Do not:
- Do not claim support for unimplemented source types or upload.

## Done

### T-013: Commit the current retrieval foundation

Status: done

Result:
- Reviewed the Passage canonical ID, retrieval runner, document metrics,
  comparison artifacts, Dense embedding cache, tests, and related docs.
- Preserved generated corpora, retrieval outputs, and embedding caches as
  ignored local artifacts.
- All 35 unit tests, `compileall`, and `git diff --check` passed before commit.

### T-012: Run the mini in-memory Dense baseline

Status: done

Result:
- `text-embedding-v4`, 1024 dimensions, 25 questions, 1,036 passages.
- R@10 `1.00`, MRR `0.8428`; reusable local cache verified.

### T-006: Run the mini BM25 baseline

Status: done

Result:
- 25 questions, 1,036 passages, R@10 `0.88`, MRR `0.6924`.
- Three semantic vocabulary-mismatch misses motivated Dense comparison.

### T-011: Reset the repository around enterprise RAG

Status: done

Result:
- The scientific project was archived externally.
- `enterprise_rag` and the generic `Passage` became the active implementation.

### T-005: Implement the mini chunking baseline

Status: done

Result:
- Recursive character splitting at `1000/150`, stable chunk IDs, no custom
  merge, 1,036 chunks over 75 documents.

### T-004: Build the raw-text loader and manifest

Status: done

Result:
- Stable document identity and source hashes without storing full text in the
  manifest.

### T-003: Build the question-centered mini corpus

Status: done

Result:
- 25 gold documents plus 50 deterministic Confluence distractors.

### T-002: Select the mini core question set

Status: done

Result:
- 25 Confluence-only questions: 10 Basic, 13 Semantic, and 2 Intra-Document
  Reasoning.

### T-009: Add provider-independent reranking foundations

Status: done

Result:
- Generic reranker contract, DashScope Qwen3 adapter, retrieve-then-rerank
  composition, traces, and fake-transport tests.

### T-001: Record the EnterpriseRAG-Bench corpus decision

Status: done

Result:
- Active docs established the question-centered Confluence direction.

## Maintenance Rules

- Update status and dependencies when a task starts, completes, blocks, or
  changes.
- Do not execute a `Plan required: yes` task from a broad roadmap discussion.
- Paid API tasks require explicit user approval after their dependencies pass.
- Record newly discovered work instead of expanding the active task
  opportunistically.
- Keep completed implementation history concise; Git and artifacts preserve
  the detailed record.
