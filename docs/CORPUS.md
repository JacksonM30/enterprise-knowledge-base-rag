# Corpus and Chunking

## Corpus

The v0 corpus is a question-centered Confluence slice from EnterpriseRAG-Bench:

- 25 selected questions.
- 25 expected gold documents.
- 50 deterministic same-source distractors.
- 75 local raw `.txt` documents.

The corpus is designed for early retrieval evaluation, not benchmark claims
against the full EnterpriseRAG dataset.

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

## Chunking Baseline

- LangChain `RecursiveCharacterTextSplitter`.
- `chunk_size=1000`.
- `chunk_overlap=150`.
- Separators: blank line, line break, `. `, space, character fallback.
- No short-chunk merge post-processing.
- `heading_path=[]` until high-confidence structure detection is justified by
  retrieval bad cases.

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
source-agnostic retrieval DTO.

## Open Questions

- Do retrieval bad cases justify heading detection?
- Should v1 tuning use character length or a model-specific token length?
- How should deleted or changed source documents invalidate persistent indexes?
