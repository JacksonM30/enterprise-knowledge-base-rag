# T-008: Chroma Persistence

## Purpose

Store already-created passages and embeddings in a local persistent index so a
later process can retrieve without embedding the full corpus again.

```text
chunks.jsonl
  -> Passage[]
  -> embedding model
  -> Chroma collection
       id       = passage.id
       document = passage.text
       metadata = passage metadata compatible with Chroma
```

At query time:

```text
question -> query embedding -> Chroma similarity search -> RetrievalResult[]
```

## Boundary

Chroma does not decide corpus selection, chunk boundaries, metadata semantics,
answer generation, citation behavior, or BM25 retrieval. It persists the dense
retrieval side after those inputs are defined.

The first implementation should:

1. Add `langchain-chroma`.
2. Build a collection from `chunks.jsonl`.
3. Persist under `indexes/enterprise_rag_v0/`.
4. Reload the collection in a new retriever instance.
5. Verify that reload does not embed the corpus again.
6. Return the existing generic `Passage` and `RetrievalResult` types.
7. Test with deterministic fake embeddings.

## Metadata

The project `Passage.metadata` contains nested values such as `heading_path`.
Chroma accepts only scalar metadata values. The Chroma adapter must therefore
define a reversible serialization policy for non-scalar values instead of
silently dropping them.

At minimum, persisted records must recover:

```text
chunk_id
doc_id
title
source_type
source_path
heading_path
chunk_index
content_hash
```

## Deferred

- Incremental upsert/delete synchronization.
- Access-control filtering.
- Embedding-model migrations.
- Chroma server or cloud deployment.
- Hybrid integration and production lifecycle management.

T-008 starts only after T-006 produces a working in-memory retrieval artifact.
