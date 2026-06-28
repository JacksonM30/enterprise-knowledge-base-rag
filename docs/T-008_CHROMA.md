# T-008: Chroma Persistence

## Purpose

Store already-created passages and embeddings in a local persistent index so a
later process can retrieve without embedding the full corpus again.

```text
chunks.jsonl
  -> ChunkStore[chunk_id -> original Passage]
  -> title_chunk_text_v1 renderer
  -> embedding model
  -> Chroma vector index
       id       = chunk_id
       document = rendered text
       metadata = minimal scalar filter fields
```

`Passage.id` is the canonical chunk ID and should be used directly as the
Chroma record ID. Do not duplicate it as `metadata["chunk_id"]`.

At query time:

```text
question
  -> query embedding
  -> Chroma similarity search
  -> ranked chunk_id + score
  -> ChunkStore hydration
  -> RetrievalResult[original Passage]
```

The retrieved Chroma `document` is not used as the returned passage text. It is
the embedding input that made the vector searchable, not the authoritative
chunk. This allows Dense retrieval to search over `title + chunk_text` while
citations, source display, and later answer context rendering still start from
the original `Passage`.

## Boundary

Chroma does not decide corpus selection, chunk boundaries, metadata semantics,
answer generation, citation behavior, or BM25 retrieval. It persists the dense
retrieval side after those inputs are defined.

The implementation is split into three bounded stages:

### T-008A: Embedding input renderer

- Render `title_chunk_text_v1` without mutating `Passage.text`.
- Keep queries, BM25, retrieval output, and citation text unchanged.
- Validate the boundary with deterministic fake embeddings.

### T-008B: Basic persistence

Implemented:

- Add `langchain-chroma`.
- Add a read-only ChunkStore that loads `chunks.jsonl` once and indexes original
  passages by stable chunk ID.
- Build a collection from `chunks.jsonl` under an ignored local path.
- Reload it in a new retriever instance without embedding corpus passages.
- Treat Chroma as a vector index: use its returned ID and score, then hydrate
  the original Passage from ChunkStore.
- Return the existing generic `Passage` and `RetrievalResult` types.
- Fail when Chroma returns an ID absent from ChunkStore; never use the rendered
  Chroma document as citation fallback.
- Validate persistence and hydration using deterministic fake embeddings.

### T-008C: Simple formal-index lifecycle

- Record only chunks SHA256/count, embedding model, dimensions, and template in
  `manifest.json`.
- Write the manifest last; manifest existence means the index is complete.
- Validate count and stable IDs before writing or loading the manifest.
- Validate the current ChunkStore artifact against the manifest before
  retrieval.
- Fail fast when the index directory already exists.

V1 deliberately does not resume interrupted insertion. A failed build has no
manifest and is unusable; it must be explicitly removed or rebuilt at a new
path. Batch insertion may still control request size in T-021, but it does not
imply restart support.

## ChunkStore

`chunks.jsonl` remains the authoritative content store. T-008B should expose a
minimal read-only interface:

```text
ChunkStore.from_jsonl(path)
ChunkStore.get(chunk_id) -> Passage
ChunkStore.get_many(chunk_ids) -> Passage[]
```

The store loads once at process startup. Duplicate IDs, malformed rows, or
missing requested IDs are integrity failures. `get_many` preserves input ID
order. The same lookup boundary can later serve `/sources/{chunk_id}`.

At 68,625 passages and the current 107 MB artifact, an in-memory dictionary is
acceptable for local V1. A database-backed content store is deferred until
deployment requirements justify it.

## Chroma Metadata

Chroma is not the authoritative content store and does not need to reconstruct
a complete Passage. Store only scalar fields needed for vector filtering, such
as:

```text
doc_id
source_type
```

The Chroma record ID is the canonical chunk ID. Full text, title, source
offsets, hashes, and nested provenance remain in ChunkStore. The rendered
Chroma `document` exists for embedding/index inspection and must not be used as
answer context or citation text.

When answer generation is added, it should render context from hydrated
Passages, not from Chroma documents. That renderer may include `Passage.title`
again, but as a structured field such as `Title: ...` next to the original
chunk body. The same title can therefore appear in both embedding input and LLM
context without being written into `Passage.text`.

## Deferred

- Consider a calibrated score threshold after formal distance distributions
  and answer-quality evidence are available; V1 keeps the fixed top-20
  candidate pool.
- Database-backed or lazy-loading ChunkStore.
- Interrupted-run recovery and resumable insertion.
- Repeated-run idempotency and automatic overwrite.
- Incremental upsert/delete synchronization.
- Access-control filtering.
- Embedding-model migrations.
- Chroma server or cloud deployment.
- Hybrid integration and production lifecycle management.

## Dependency Gate

The T-008 sequence is no longer blocked by the mini retrieval baseline. It
starts only after:

- T-018 freezes Chunking V1;
- T-020 decides the embedding input contract.

T-008A through T-008C have validated rendering, persistence, and minimal
lifecycle behavior with fake embeddings. The paid full-corpus build is a
separate task, T-021, and requires explicit user approval.
