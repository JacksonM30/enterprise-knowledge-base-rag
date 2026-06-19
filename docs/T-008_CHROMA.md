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

`Passage.id` is the canonical chunk ID and should be used directly as the
Chroma record ID. Do not duplicate it as `metadata["chunk_id"]`.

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
3. Persist under a versioned ignored Confluence index path.
4. Reload the collection in a new retriever instance.
5. Verify that reload does not embed the corpus again.
6. Return the existing generic `Passage` and `RetrievalResult` types.
7. Test with deterministic fake embeddings.

For formal V1, Chroma also needs an index manifest and resumable, idempotent
batch insertion. A collection is queryable as a formal index only after it is
marked complete and its stored record count passes validation.

## Metadata

The project `Passage.metadata` contains nested values such as `heading_path`.
Chroma accepts only scalar metadata values. The Chroma adapter must therefore
define a reversible serialization policy for non-scalar values instead of
silently dropping them.

At minimum, persisted records must recover `Passage.id` plus:

```text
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

## Dependency Gate

T-008 is no longer blocked by the mini retrieval baseline. It starts only
after:

- T-018 freezes Chunking V1;
- T-020 decides the embedding input contract.

T-008 validates persistence with fake embeddings. The paid full-corpus build is
a separate task, T-021, and requires explicit user approval.
