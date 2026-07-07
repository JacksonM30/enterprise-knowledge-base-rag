# Roadmap

## V1 Goal

Build an internship-facing, end-to-end RAG system over the complete
EnterpriseRAG-Bench Confluence corpus.

```text
5,189 Confluence documents
  -> versioned manifest and chunks
  -> BM25 / Dense / Hybrid
  -> selected retriever + Qwen3 reranker
  -> answers with chunk citations
  -> retrieval, answer, and citation evaluation
  -> persistent Chroma index
  -> read-only FastAPI and portfolio evidence
```

See [CONFLUENCE_V1.md](CONFLUENCE_V1.md) for the complete design and
[DECISIONS.md](DECISIONS.md) for accepted and open decisions.

## Current State

The development foundation is complete on a 75-document mini corpus, and the
formal corpus manifest is materialized:

- raw-text extraction, manifest, and chunk artifacts;
- stable `Passage` retrieval DTO;
- BM25 and Dense baselines over 25 questions;
- Hybrid and reranking components;
- inspectable retrieval artifacts and embedding cache.
- 5,189 unchanged Confluence sources with a deterministic, versioned manifest
  covering all 36 core gold documents.
- 68,625 formally audited chunks with title exclusion, strict source offsets,
  and deterministic document/chunk hashes.
- full-corpus BM25 over all 36 core questions, preserving original top-20
  chunks and reaching gold document recall@20 of `0.50`.

Phase 3 and the T-020 embedding-input decision are complete. Formal Dense V1
will use `title_chunk_text_v1`, and T-008A has implemented its renderer. The
basic Chroma index and ChunkStore hydration are also implemented in T-008B.
T-008C added a minimal Chroma manifest lifecycle. The next gate is T-021: one
approved formal Dense index build. The first paid attempt exposed Chroma's
local upsert-size limit; bounded insertion fixed that defect. The second build
completed on 2026-06-27 with 68,625 persisted records, a valid manifest, a
clean reload, and three successful top-20 smoke queries. T-021 is complete;
the next gate is T-022, a controlled BM25, Dense, and Hybrid comparison over
the same 36 core questions. The formal comparison completed on 2026-06-28:
BM25, Dense, and Hybrid reached mean document recall@20 of `0.5000`, `0.7778`,
and `0.7222`, respectively, with 36/36 successful questions and 20 candidates
per question. Dense is selected because Hybrid fixes no Dense miss and
regresses on two questions. T-022 is complete; T-010 reranking is the next
gate. Its artifact-backed runner and offline validation are prepared; the next
controlled action was a five-question Qwen3 reranking smoke run. It completed
without errors, improved the selected sample's recall@5 from `0.60` to `1.00`,
and preserved all three initial hits. This is integration evidence only; the
complete 36-question run then improved recall@5 from `0.6389` to `0.7500` and
MRR from `0.5380` to `0.6829`, with four fixes, no regressions, and no request
errors. T-010 is complete. T-007 then completed all 36 generation calls: 35
records are structurally valid, while `qst_0190` is preserved as one explicit
format failure. T-023 answer and citation evaluation is the current gate. Its
offline evaluator, GLM transport, four boundary tests, and 36-row input are
prepared. A one-request live transport smoke confirmed that GLM-5.2 returns
separate thinking and final-content streams and that internal reasoning is not
persisted. The fixed five-question GLM evaluation smoke then completed with 24
error-free judge traces, valid artifact hashes, and expected forced-zero
handling for `qst_0190`. The complete 36-question run then reached correctness
`47.22%`, completeness `51.11%`, and document recall `61.11%`, with two gold
corrections, one preserved pipeline failure, and 202 error-free traces. T-023
then completed its GPT-5.5 High second-model review over all 36 records. The
review covered all 49 generated citations, found 44 supported, and agreed with
GLM correctness on 35/36 questions. T-023 and Phase 6 are complete.

The current short-term priority is **Resume Release V0**: make the repository
accurate and readable for GitHub and internship applications before adding more
experiments. T-024/T-027 remain useful future multi-document evaluation work,
but they no longer block the first public project link. T-025 FastAPI is the
next highest-value engineering addition after this release checkpoint.

## Phase 1: Foundation Checkpoint

Goal:
- Commit the current Passage, BM25, Dense, metric, artifact, test, and
  documentation work as a reproducible checkpoint.

Exit gate:
- Tests and static checks pass.
- Existing mini-corpus artifacts remain reproducible and untouched.

## Phase 2: Mini Retrieval Closure

Goal:
- Upgrade retrieval metrics for single- and multi-gold questions.
- Connect Hybrid to the existing runner.
- Compare BM25, Dense, and Hybrid on the same 25-question mini corpus.

Exit gate:
- One artifact schema supports all three retrievers.
- Fixed and regressed questions are inspectable.
- Results are described as implementation validation, not final selection.

## Phase 3: Formal Confluence Corpus

Goal:
- Pin EnterpriseRAG-Bench release and question revisions.
- Select the 36-question core set.
- Build the complete 5,189-document manifest.
- Separate title from body and freeze Chunking V1 after a bounded audit.
- Run full-corpus BM25 before any formal full embedding.

Exit gate:
- Dataset files and question selection have checksums.
- All core gold documents exist.
- No empty or title-only chunks remain.
- Repeated builds produce stable chunk IDs and hashes.
- Full-corpus BM25 artifacts and top-20 misses are available.

## Phase 4: Embedding Contract and Persistence

Goal:
- Apply the accepted `title_chunk_text_v1` embedding contract.
- Implement and validate local Chroma persistence with fake embeddings.
- Use a simple fail-fast index lifecycle instead of automatic resume.
- Perform one approved full-corpus `text-embedding-v4` build.

Exit gate:
- Corpus, chunker, embedding template, model, dimensions, and collection
  identity are recorded in an index manifest.
- Chroma result IDs hydrate against the exact hashed `chunks.jsonl` artifact
  through a read-only ChunkStore.
- Reloading does not embed corpus chunks again.
- Incomplete indexes have no manifest and cannot be loaded or silently resumed.

## Phase 5: Retrieval and Reranking Selection

Goal:
- Compare BM25, Dense, and Hybrid on the full corpus and 36 core questions.
- Select the first-stage method by candidate document recall at 20.
- Evaluate Qwen3 reranking from candidate top 20 to final top 5.

Exit gate:
- The final retrieval pipeline is selected using aggregate metrics, latency,
  and per-question bad cases.
- Reranking traces preserve both stages and paid-call metadata.

## Phase 6: Answer and Citation Evaluation

Goal:
- Generate answers and `cited_chunk_ids` for all 36 core questions.
- Run the pinned EnterpriseRAG-Bench v1 rubric with an independent GLM-5.2
  judge.
- Review citation support and final answers with GPT-5.5 High as a separately
  reported second-model check.

Exit gate:
- Answer, context, citations, model/prompt versions, and latency are preserved.
- Correctness, completeness, citation validity, citation support, and
  cross-model disagreements are inspectable.
- Automatic and second-model results remain separately labeled; neither is
  presented as human evaluation or an official leaderboard score.

## Resume Release V0: Public Project Readiness

Goal:
- Make the repository suitable for a GitHub link and resume discussion.
- Present completed retrieval, reranking, generation, citation, and evaluation
  work without overstating unimplemented API or production features.

Exit gate:
- README is accurate, defaults to Chinese, and links to an English version.
- Portfolio wording distinguishes implemented evidence, limitations, and next
  steps.
- FastAPI, Docker, Query Rewrite, HyDE, and expanded question coverage are
  described only as future work.

## Phase 7: Complete Confluence Question Coverage

Status:
- Optional future extension after Resume Release V0.

Goal:
- Select every remaining question whose `source_types` is exactly Confluence.
- Extend retrieval evaluation for multi-gold and no-gold behavior.
- Generate answers for all remaining Confluence-only questions.
- Evaluate complex, conflicting, completeness, and unanswerable behavior by
  question type.

Exit gate:
- Every Confluence-only question in the pinned revision has a saved answer
  artifact or an explicit provider/pipeline error.
- Retrieval and answer metrics use question-type-appropriate denominators.
- Core and expanded results remain separately reported.
- Mixed-source questions remain explicitly excluded.

## Phase 8: Read-Only API and Portfolio

Status:
- Next engineering phase after the public README/release cleanup.

Goal:
- Serve the fixed corpus and selected pipeline through FastAPI.
- Produce reproducible commands, architecture diagram, bad-case report,
  Swagger/curl examples, and screenshots.

Exit gate:
- `/health`, `/chat`, `/sources/{chunk_id}`, and `/eval` work against the
  versioned index.
- README clearly distinguishes implemented behavior, evaluated behavior, and
  non-goals.

## V1 Non-Goals

- source types other than Confluence;
- questions that require Confluence plus another source type;
- full 500K-document EnterpriseRAG ingestion;
- document upload, deletion, synchronization, or ACL filtering;
- frontend UI;
- query rewrite, multi-query, or decomposition;
- broad chunk-size/overlap tuning;
- uncertain heading inference;
- repeated full-corpus embedding runs without an explicit decision.
