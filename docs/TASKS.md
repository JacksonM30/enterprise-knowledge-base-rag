# Tasks

This file tracks executable work items for the active enterprise/internal
local text RAG direction with optional Markdown-style structure.

Keep `ROADMAP.md` strategic. Put concrete work here when it is large enough to
matter, but do not turn this file into a scratchpad for every tiny edit.

## Inbox

### T-010: Evaluate Qwen3 reranking on EnterpriseRAG

Status: todo
Priority: P2
Phase: Milestone 3

Why now:
- The reranker client and two-stage retrieval trace exist, but effectiveness
  cannot be judged without the active enterprise corpus.

Done when:
- The same EnterpriseRAG candidates are compared before and after reranking.
- Evaluation records candidate recall, final recall/MRR, latency, token usage,
  and manually inspected rank changes.

Do not:
- Do not claim an improvement from 3-5 smoke examples.
- Do not enable reranking by default before the 20-30 question comparison.

Notes:
- Blocked in practice by T-006.
- Start with `candidate_k=20`, `top_k=5`, and 3-5 inspected API calls before
  running the full mini evaluation.

### T-006: Run BM25/in-memory dense retrieval smoke

Status: todo
Priority: P1
Phase: Milestone 1

Why now:
- Retrieval recall must be inspectable before adding Chroma or API layers.

Done when:
- Existing retriever interfaces can retrieve over raw-text-derived chunks from
  `chunks.jsonl`.
- A small artifact records question, retrieved docs/chunks, gold doc IDs, and
  latency.

Do not:
- Do not add Chroma in this task.

Notes:
- Load `chunks.jsonl` through the generic `Passage` adapter.
- Evaluate document-level recall first because current gold labels are document
  IDs rather than chunk IDs.

### T-007: Add document QA generation artifact

Status: todo
Priority: P2
Phase: Milestone 1

Why now:
- The portfolio story needs end-to-end answer plus citation evidence, not only
  retrieval.

Done when:
- A local run produces `answer`, `cited_chunk_ids`, retrieved context, and
  latency for a few selected questions.

Do not:
- Do not scale API calls before 3-5 examples have been inspected.

Notes:
- Define a small enterprise-specific artifact; the archived scientific project
  is reference material, not a compatibility target.

### T-008: Add Chroma persistence

Status: todo
Priority: P2
Phase: Milestone 2

Why now:
- Persistent indexing becomes useful after the mini local text loop works.

Done when:
- A Chroma-backed index can be built and reused from an ignored local output
  path.

Do not:
- Do not start this before T-006 has a working retrieval artifact.

Notes:
- Chroma is the preferred first persistent vector-store candidate.
- See `T-008_CHROMA.md` for the current explanation, early-validation boundary,
  and proposed implementation plan.

## Next

No tasks yet.

## In Progress

No tasks yet.

## Blocked

No tasks yet.

## Done

### T-011: Reset repository around enterprise RAG

Status: done
Priority: P0
Phase: Milestone 0

Why now:
- Historical scientific benchmark code obscured the active enterprise data flow
  and forced new retrieval code through dataset-specific types.

Done when:
- The scientific project is preserved in a verified external archive.
- The active package is `enterprise_rag`.
- Historical corpora, runners, analysis, evaluation, notebooks, and outputs are
  removed from the active repository.
- Retrieval uses a source-agnostic `Passage` with complete chunk metadata.

Notes:
- Archive:
  `../../scientific-rag-evaluation-archive-2026-06-18/`.
- The active repository intentionally does not preserve old runner or artifact
  compatibility.

### T-005: Implement structure-aware chunking over raw text documents

Status: done
Priority: P1
Phase: Milestone 1

Why now:
- Stable chunks and citation IDs are required before retrieval and answer
  artifacts are meaningful.

Done when:
- Chunker reads raw text through manifest `source_path` and writes a
  `chunks.jsonl` artifact.
- Each chunk has stable `chunk_id = doc_id::chunk_0000` style IDs.
- Chunk metadata includes `doc_id`, `source_type`, `source_path`,
  `heading_path`, `chunk_index`, approximate size, and source `content_hash`.
- Each chunk stores its own retrievable `text`; later retrieval and evaluation
  should use `chunks.jsonl` rather than rereading raw source files.

Do not:
- Do not tune chunking heavily before retrieval artifacts exist.
- Do not make broad semantic guesses about headings from all-caps lines,
  colon-ended lines, or short standalone lines.

Notes:
- Completed with LangChain `RecursiveCharacterTextSplitter` wrapped by
  `enterprise_rag.corpus.chunking`.
- Default params: `chunk_size=1000`, `chunk_overlap=150`.
- Output: `outputs/enterprise_rag/mini_corpus_v0/chunks.jsonl`.
- All non-empty LangChain splitter outputs are preserved without merge
  post-processing.
- Current mini corpus output has 1036 chunks over 75 docs.
- `heading_path` is intentionally empty in v1; structure detection can be added
  after retrieval smoke shows whether it is needed.

### T-004: Build raw text document loader and manifest

Status: done
Priority: P1
Phase: Milestone 1

Why now:
- The source-of-truth input for v1 should be local `.txt` or `.md` files, with
  stable document identity recorded separately from chunking.

Done when:
- A loader can scan the selected local text files and produce a manifest with
  `doc_id`, `title`, `source_type`, `source_path`, `content_hash`, and
  metadata.
- The manifest does not store full document text.
- The manifest is enough for the chunker to locate the raw source file and
  detect when the source file has changed.

Do not:
- Do not commit full converted corpora.
- Do not rewrite, clean, or normalize source text in this task.
- Do not force `.txt` files into Markdown format.

Notes:
- Completed with `enterprise_rag.corpus.enterprise_rag` and
  `enterprise_rag.runners.build_enterprise_rag_mini_corpus`.
- Manifest output:
  `outputs/enterprise_rag/mini_corpus_v0/manifest.jsonl`.
- Loader manifest records document identity and content hash only; it does not
  store full document text.

### T-003: Build question-centered mini corpus

Status: done
Priority: P0
Phase: Milestone 1

Why now:
- Retrieval recall is only meaningful when selected questions' gold documents
  are present in the local corpus.

Done when:
- Required Confluence release slices or Hugging Face records are downloaded
  into ignored local data/output paths.
- Every selected `expected_doc_id` is present.
- A controlled set of same-source distractor documents is included.

Do not:
- Do not import the full 500K-document dataset.
- Do not commit release zips, extracted docs, or generated corpus files.

Notes:
- Completed with 25 gold documents and 50 deterministic Confluence distractors.
- Config: `configs/enterprise_rag_mini_corpus_v0.json`.
- Raw local text output:
  `data/raw/enterprise_rag/mini_corpus_v0/confluence/`.
- Manifest output:
  `outputs/enterprise_rag/mini_corpus_v0/manifest.jsonl`.

### T-002: Select Confluence-first mini question set

Status: done
Priority: P0
Phase: Milestone 1

Why now:
- The first corpus must be built around questions whose gold documents are
  present; random document sampling would invalidate evaluation.

Done when:
- 20-30 questions are selected from EnterpriseRAG-Bench.
- Selected questions prioritize `basic`, `semantic`, and
  `intra-document reasoning`, with at most a few `constrained` questions.
- Selected questions all have non-empty `expected_doc_ids`.

Do not:
- Do not include `high_level`, `info_not_found`, `conflicting_info`,
  `completeness`, or metadata-only extra questions in the first set.

Notes:
- Completed on 2026-06-17 with 25 Confluence-only questions.
- Selection config: `configs/enterprise_rag_confluence_v0.json`.
- Ignored full artifact:
  `outputs/enterprise_rag/confluence_questions_v0.jsonl`.
- Distribution: 10 `basic`, 13 `semantic`, and 2
  `intra_document_reasoning`; every selected question has exactly one
  `expected_doc_id`.

### T-009: Add provider-independent Qwen3 reranking foundation

Status: done
Priority: P2
Phase: Milestone 2

Why now:
- A small independent infrastructure component could be implemented without
  fixing the future corpus or chunk schema.

Done when:
- A provider-independent `Reranker` interface exists.
- DashScope `qwen3-rerank` maps API result indexes back to original passages.
- Any base retriever can be wrapped with candidate and final top-k separation.
- Artifacts can preserve initial candidates, reranked results, latency, token
  usage, request ID, and failure status.

Do not:
- Do not run or claim EnterpriseRAG effectiveness evaluation in this task.
- Do not make reranking the default retrieval path.

Notes:
- Completed with fake-transport tests; no paid API call was made.

### T-001: Document EnterpriseRAG-Bench corpus decision

Status: done
Priority: P0
Phase: Milestone 1

Why now:
- The corpus direction determines the next several implementation tasks.

Done when:
- `docs/EnterpriseRAG.md` records source facts, scope, risks, and the
  question-centered mini-corpus strategy.
- `ROADMAP.md` and `CORPUS.md` reflect EnterpriseRAG-Bench as the active corpus
  direction.

Do not:
- Do not download or commit upstream corpus data in this task.

Notes:
- Completed as documentation/control-plane work on 2026-06-04.

## Task Template

```md
### T-000: <task title>

Status: todo
Priority: P0 | P1 | P2 | P3
Phase: <roadmap phase or N/A>

Why now:
- <reason this task matters now>

Done when:
- <observable completion criteria>

Do not:
- <explicit scope limits>

Notes:
- <optional context>
```

## Maintenance Rules

- Add a task for substantial work that cannot be completed as a tiny one-off.
- Update task status when work starts, completes, blocks, or becomes obsolete.
- Keep each task small enough for one focused session when possible.
- Record discovered follow-up work here instead of expanding the current task
  opportunistically.
- Leave durable project-direction decisions in `ROADMAP.md` unless a separate
  decisions file is introduced later.
