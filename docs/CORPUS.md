# Corpus and Chunking

## Current Mini Corpus

The v0 corpus is a question-centered Confluence slice from EnterpriseRAG-Bench:

- 25 selected questions.
- 25 expected gold documents.
- 50 deterministic same-source distractors.
- 75 local raw `.txt` documents.

The corpus is designed for early retrieval evaluation, not benchmark claims
against the full EnterpriseRAG dataset.

See [DATASET.md](DATASET.md) for upstream dataset scale, source types, question
categories, official links, and known limitations. This document only defines
the subset and processing choices used by the current project.

## Formal V1 Corpus

The planned formal corpus uses all Confluence documents from
EnterpriseRAG-Bench release `v1.0.0`:

```text
5,189 documents
36 core single-gold questions
19 Basic + 15 Semantic + 2 Intra-Document Reasoning
```

Release `v1.0.0`, both Confluence archives, and the 500-question source are
pinned and hash-verified by `configs/enterprise_rag_release_v1.json`. The
36-question core selection is generated deterministically under
`outputs/enterprise_rag/formal_v1/`.

All 5,189 source documents are now materialized unchanged under the ignored
formal raw-data directory. The deterministic manifest contains 5,189 unique
document IDs, covers all 36 core gold documents, and has SHA256:

```text
1e232f5db8d8a93df7c901e8d13bbda10bcc59de78cff0a8750c6d480ccf47a7
```

Each manifest record contains only document-level fields plus an `archive_id`
and archive member path. Corpus/release identity and the two archive
definitions are stored once in `manifest_summary.json`. Formal chunks remain
planned under T-018.

## Source Policy

Raw `.txt` or `.md` files are the source of truth. Before chunking, the project
does not rewrite, clean, normalize, or force content into Markdown.

The manifest stores:

```text
doc_id
title
source_type
source_path
content_hash
metadata
  archive_id
  source_archive_member
```

It intentionally does not store full document text.

## Chunk Schema

`chunks.jsonl` records contain:

```text
chunk_id
doc_id
source_type
source_path
title
heading_path
chunk_index
text
char_count
token_count
content_hash
metadata
```

Chunk IDs use `doc_id::chunk_0000` and serve as citation IDs.

## Current Chunking Baseline

- LangChain `RecursiveCharacterTextSplitter`.
- `chunk_size=1000`.
- `chunk_overlap=150`.
- Separators: blank line, line break, `. `, space, character fallback.
- No short-chunk merge post-processing.
- `heading_path=[]` until high-confidence structure detection is justified by
  retrieval bad cases.

Dry inspection of all 5,189 source documents estimated 69,883 chunks and found
961 first chunks containing only a title. Formal Chunking V1 will therefore
separate the first non-empty title line from the body before applying the same
`1000/150` splitter. This is a planned correction, not current behavior.

V1 does not include broad parameter tuning, uncertain heading inference, or
general short-chunk merging. See `CONFLUENCE_V1.md` and decision D-006.

## Retrieval Adapter

Persisted chunks are converted to:

```python
Passage(
    id=chunk["chunk_id"],
    text=chunk["text"],
    title=chunk["title"],
    metadata={
        # all document, chunk, splitter, and source-offset metadata
    },
)
```

`DocumentChunk` remains the persisted schema. `Passage` is only the
source-agnostic retrieval DTO. `Passage.id` is the canonical chunk ID, so
`metadata` deliberately does not repeat `chunk_id`.

## Open Questions

- Should formal embeddings use `chunk_text` or `title + chunk_text`?
- Which independent judge model and rubric should evaluate generated answers?

Document mutation, deletion, and persistent-index synchronization are outside
the read-only V1 scope.
