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
separate generated artifacts.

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
chunk_content_hash
source_start_char
source_end_char
metadata
```

Chunk IDs use `doc_id::chunk_0000` and serve as citation IDs.
They are deterministic within the fixed corpus/chunker version, but are not
promised to survive edits to a source document.

## Current Chunking Baseline

- LangChain `RecursiveCharacterTextSplitter`.
- `chunk_size=1000`.
- `chunk_overlap=150`.
- Separators: blank line, line break, `. `, space, character fallback.
- No short-chunk merge post-processing.
- `heading_path=[]` until high-confidence structure detection is justified by
  retrieval bad cases.

Formal Chunking V1 separates the first non-empty title line from the body and
applies the same `1000/150` splitter. It produced:

```text
5,189 chunked documents
68,625 chunks
107 MB chunks.jsonl
min / p50 / p90 / max chars: 1 / 825 / 988 / 1000
156 chunks below 100 chars
1,363 chunks below 200 chars
```

The chunks artifact SHA256 is:

```text
b65a2a188b06a87a578674f803f3dc2a62a47a968f3b77c1843cc8fd89f7f27d
```

All source offsets map exactly back to raw text. Empty, title-only, missing
document, duplicate-ID, offset, document-hash, and chunk-hash error counts are
zero. An 18-document deterministic review sample found no title leakage,
content loss, or systematic offset defect.

Short chunks remain an observation rather than an automatic error. Most
inspected examples were real terminal labels or short source sections; one
punctuation-only fragment and a few punctuation-leading boundaries remain from
the fixed splitter. T-019 will show whether they create retrieval bad cases.

Global corpus, chunker, and splitter identity lives in
`chunks_summary.json`. Chunk rows contain only chunk/document-level fields and
manifest provenance. V1 does not include broad parameter tuning, uncertain
heading inference, or general short-chunk merging. See `CONFLUENCE_V1.md` and
decision D-006.

## Retrieval Adapter

Persisted chunks are converted to:

```python
Passage(
    id=chunk["chunk_id"],
    text=chunk["text"],
    title=chunk["title"],
    metadata={
        # all document, chunk, provenance, and source-offset metadata
    },
)
```

`DocumentChunk` remains the persisted schema. `Passage` is only the
source-agnostic retrieval DTO. `Passage.id` is the canonical chunk ID, so
`metadata` deliberately does not repeat `chunk_id`.

For persistent Dense retrieval, `chunks.jsonl` remains the authoritative
content artifact. A read-only ChunkStore loads it by `chunk_id`; Chroma returns
ranked IDs and scores that are hydrated back into original Passages. Chroma
does not replace or duplicate the complete chunk schema.

Formal Dense V1 will index `title_chunk_text_v1`:
`title.strip() + "\n\n" + chunk_text`, falling back to chunk text when title
is empty. This derived embedding input does not alter `DocumentChunk.text`,
`Passage.text`, source offsets, or citation content. BM25 remains
chunk-text-only. T-008A owns the renderer and T-008C owns index identity.

## Open Questions

- Which independent judge model and rubric should evaluate generated answers?

Document mutation, deletion, and persistent-index synchronization are outside
the read-only V1 scope.
