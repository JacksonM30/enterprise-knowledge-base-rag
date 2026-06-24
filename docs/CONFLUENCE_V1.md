# Enterprise Confluence RAG V1

## Purpose

This document preserves the complete V1 direction. `ROADMAP.md` remains
strategic, `TASKS.md` controls execution, and `DECISIONS.md` records decisions
that should not be repeatedly reopened without new evidence.

V1 is an internship-facing RAG system over the complete Confluence portion of
EnterpriseRAG-Bench. It is not a full 500K-document benchmark submission and
does not claim support for Slack, Gmail, Jira, or other source types.

## V1 Outcome

```text
EnterpriseRAG-Bench v1.0.0 Confluence documents
  -> reproducible manifest and chunks
  -> BM25 / dense / hybrid retrieval
  -> one selected candidate retriever
  -> Qwen3 reranking
  -> answer generation with chunk citations
  -> retrieval, answer, and citation evaluation
  -> persistent Chroma index
  -> read-only FastAPI
  -> bad-case report, architecture diagram, and demo evidence
```

The API is intentionally read-only in V1. It serves a fixed, versioned corpus
and index; document upload, deletion, synchronization, and a frontend are not
part of this version.

## Current Foundation

The existing mini corpus is a development fixture, not the final evaluation
corpus:

```text
25 Confluence-only questions
+ 25 expected documents
+ 50 deterministic distractors
= 75 documents and 1,036 chunks
```

Implemented foundations:

- raw-text extraction, manifest creation, and stable document identity;
- `chunks.jsonl` with stable chunk IDs and source metadata;
- source-agnostic `Passage` retrieval DTO;
- BM25, in-memory dense, hybrid, and reranking components;
- DashScope `text-embedding-v4` client and Qwen3 reranker client;
- inspectable retrieval artifacts and document-level metrics;
- reusable embedding cache for the mini dense baseline.

Mini-corpus results:

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.60 | 0.76 | 0.76 | 0.88 | 0.6924 |
| Dense v4 | 0.76 | 0.92 | 0.92 | 1.00 | 0.8428 |

These results validate the pipeline and expose lexical/semantic tradeoffs.
They are not final method-selection evidence because the corpus is small and
each of the 25 questions changes an aggregate rate by four percentage points.

## Formal Corpus Direction

The formal V1 corpus uses both Confluence archives from EnterpriseRAG-Bench
release `v1.0.0`.

Observed local release contents:

```text
5,189 documents
51,084,095 raw text characters
68,625 frozen Chunking V1 chunks
13.47 mean chunks per document
```

The formal build must record release asset URLs and SHA256 digests. The
question file or selected question artifact must also be versioned and hashed;
the upstream repository's README and question distribution have changed over
time, so "latest" is not a reproducible dataset identity.

### Core and Complete Confluence Question Sets

The core set is used to choose the retrieval pipeline:

```text
36 Confluence-only questions
19 Basic
15 Semantic
2 Intra-Document Reasoning
exactly one expected_doc_id per question
```

The complete Confluence question set is the final V1 answer scope. It contains
every question in the pinned upstream question revision whose `source_types`
is exactly Confluence. The 36 core questions are the first delivery slice, not
the final question count.

After the core retrieval and answer loop works:

1. add all remaining Confluence-only questions to retrieval evaluation;
2. add metric behavior appropriate to multi-gold and no-gold questions;
3. generate answers for every Confluence-only question;
4. report results by question type and by core/expanded set.

This expanded set includes complex question types where available, such as
multi-document, constrained, project-related, conflicting, completeness, and
unanswerable behavior. Questions that also require Slack, Gmail, Jira, or
another source type remain outside V1 because the required source corpus is not
indexed.

Core and expanded results must not be collapsed into one unexplained score:
they test different retrieval and answer behaviors.

## Chunking V1

The existing baseline uses LangChain
`RecursiveCharacterTextSplitter`:

```text
chunk_size=1000 characters
chunk_overlap=150 characters
separators=["\n\n", "\n", ". ", " ", ""]
heading_path=[]
```

This is an engineering baseline, not a claim that `1000/150` is globally
optimal. V1 will not run a broad parameter search.

Current evidence:

- mini-corpus chunk length median: `819` characters;
- mini-corpus P90: `983` characters;
- configured overlap is not guaranteed overlap;
- among 961 adjacent mini-corpus chunk pairs, 686 have no literal overlap;
- actual mean overlap is about 22 characters and maximum overlap is 149;
- the full-corpus dry inspection found 1,114 chunks below 100 characters;
- 961 full-corpus first chunks contain only the document title.

The title-only behavior is a concrete defect, not a tuning preference.
Chunking V1 therefore separates the first non-empty title line from the body:

```text
title -> document/chunk metadata
remaining body -> text splitter
```

The raw source file remains unchanged. V1 does not infer headings from
all-caps lines, colon-ended lines, or other uncertain layout signals. It also
does not perform general short-chunk merging. After title separation, a small
sanity review and full BM25 run determine whether there is evidence of a real
chunking failure. Without such evidence, `1000/150` is frozen for V1.

Implemented T-018 results:

```text
5,189 documents
68,625 chunks
0 empty, title-only, missing-document, offset, or hash errors
156 chunks below 100 characters
```

Two builds produced identical chunk, summary, and audit hashes. An
18-document length-stratified/core-gold review found no title leakage, content
loss, or systematic offset defect. Low-frequency short punctuation fragments
remain documented for retrieval bad-case inspection rather than being merged
or tuned away without evidence.

The formal chunk artifact should distinguish:

- source document `content_hash`;
- individual `chunk_content_hash`;
- `corpus_version`;
- `chunker_version`;
- source offsets;
- stable `chunk_id`.

## Embedding Cost Gate

The project intends to pay for one formal full-corpus document embedding run.
This does not mean embeddings can never be rebuilt; it means V1 avoids
avoidable repeated runs.

Before approval for the formal run:

1. dataset and question revisions are fixed;
2. full manifest and chunk artifacts are built and audited;
3. title-only chunks are removed;
4. full-corpus BM25 runs successfully;
5. chunking V1 is frozen;
6. the embedding input contract is explicitly decided;
7. Chroma rendering, persistence, ChunkStore hydration, and minimal manifest
   lifecycle work with fake embeddings.

The formal Dense embedding input contract is:

```text
template: title_chunk_text_v1
input: title.strip() + "\n\n" + chunk_text
fallback: chunk_text when title is empty
```

The decision follows a deterministic inspection of 10 formal BM25 top-20
misses: rough human labeling found clear title signal in eight and little
material benefit in two. This is design evidence, not a measured Dense recall
improvement. The title-prefixed text is only the Dense index input; persisted
chunk bodies and citation text remain unchanged, and BM25 remains
chunk-text-only. T-008A implements the renderer and T-008C implements
versioned index identity.

The intended formal model remains:

```text
provider: DashScope
model: text-embedding-v4
dimensions: 1024
```

## Retrieval and Reranking

The mini-corpus Hybrid run verifies orchestration, artifact shape, and
comparison logic. It does not choose the production retriever.

Formal retrieval selection runs BM25, Dense, and Hybrid on the same full
corpus and 36-question core set. The metric schema must support both single-
and multi-gold questions:

- document hit at k;
- fraction of expected documents recalled at k;
- whether all expected documents were recalled at k;
- first relevant rank and reciprocal rank;
- latency;
- per-question fixed and regressed cases.

`k` refers to ranked chunks. Multiple chunks from one document do not increase
document recall.

Reranking is not evaluated separately on all three first-stage retrievers.
The first-stage method with the strongest candidate document recall at 20 is
selected, then evaluated as:

```text
selected retriever top 20
  -> Qwen3 reranker
  -> final top 5
```

Artifacts preserve both stages, rank changes, token usage, request ID, and
latency. A reranker cannot recover a gold document absent from its candidate
pool.

## Answer and Citation Loop

All 36 core questions receive generated answers after the final top-five
retrieval context is selected. This first pass validates the generation,
citation, judge, and human-review workflow.

After that workflow is stable, every remaining Confluence-only question in the
pinned question revision also receives an answer. The final V1 claim is
"answers all Confluence-only benchmark questions," not "answers only the
36-question core set."

Each record preserves:

```text
question and gold data
retrieval and reranking trace
context chunks
answer
cited_chunk_ids
model and prompt versions
retrieval, reranking, generation, and total latency
```

Evaluation uses two tracks:

- an independent LLM judge produces initial correctness, answer-fact
  completeness, and citation-support judgments;
- the user manually reviews all 36 questions;
- both outputs and disagreements are retained;
- human review is authoritative in portfolio claims.

For the expanded set, automatic evaluation runs over all records and manual
review prioritizes disagreements, errors, and representative examples by
question type. The 36-question core remains the fully human-reviewed set.

Citation checks distinguish:

- cited ID exists in supplied context;
- cited chunk belongs to an expected document;
- cited text actually supports the answer.

The judge model and rubric remain an explicit future decision.

## Serving and Portfolio

The read-only FastAPI target is:

```text
GET  /health
POST /chat
GET  /sources/{chunk_id}
GET  /eval
```

No `/upload` endpoint is implemented in V1. Swagger, curl examples, retrieval
artifacts, architecture diagrams, bad-case tables, and screenshots provide the
demo surface.

## Explicit Non-Goals

- non-Confluence source types;
- the full 500K-document EnterpriseRAG corpus;
- document upload, deletion, synchronization, or ACL filtering;
- a frontend;
- query rewrite, multi-query, or decomposition;
- heading inference from uncertain formatting;
- broad chunk-size/overlap tuning;
- repeated full-corpus embedding runs without an explicit decision;
- reranking all first-stage retrievers merely to create more experiments.

## Open Decisions

Only this decision remains intentionally open:

- independent LLM judge model and evaluation rubric.

It must be resolved in its own task before dependent paid work begins.
