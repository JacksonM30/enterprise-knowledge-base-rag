# Architecture

## Current Implemented Flow

```text
EnterpriseRAG release archives
  -> question-centered mini corpus or full 5,189-document corpus
  -> raw .txt source files
  -> document manifest
  -> chunks.jsonl
  -> Passage[]
  -> BM25 / dense / hybrid retrieval
  -> selected Dense retrieval and Qwen3 reranking
  -> retrieval artifacts
  -> Qwen3.6 Plus answers with cited chunk IDs
  -> prepared EnterpriseRAG-Bench v1 / GLM-5.2 evaluation input
```

The source files remain the source of truth. Mini and formal manifest builders
record identity and location without embedding source text. Formal
`chunks.jsonl` uses title exclusion and strict source offsets.
Formal corpus/release metadata is stored once in `manifest_summary.json`;
manifest rows reference their archive through `metadata.archive_id`.

## Target V1 Flow

The following is planned and must not be described as already implemented:

```text
EnterpriseRAG-Bench v1.0.0 Confluence archives
  -> versioned 5,189-document manifest (implemented)
  -> title/body separation and Chunking V1 (implemented)
  -> versioned chunks.jsonl (implemented)
  -> BM25 + Chroma Dense + Hybrid
  -> selected candidate retriever
  -> Qwen3 reranker
  -> answer generation with cited chunk IDs (implemented)
  -> pinned answer evaluator and GLM-5.2 transport (implemented offline)
  -> answer and citation evaluation artifacts (paid run pending)
  -> read-only FastAPI
```

See `CONFLUENCE_V1.md` for the design and `TASKS.md` for dependency gates.

## Package Structure

```text
src/enterprise_rag/
  corpus/
    enterprise_rag.py   mini/full corpus extraction and manifests
    chunking.py         raw-text chunking and chunk records
  retrieval/
    types.py            generic Passage DTO
    passages.py         chunks.jsonl adapter
    embedding_inputs.py versioned document-embedding renderer
    chunk_store.py      read-only chunk_id-to-Passage lookup
    chroma.py           persistent dense index with ID hydration
    base.py             Retriever and RetrievalResult
    bm25.py             lexical retrieval
    dense.py            in-memory vector retrieval
    hybrid.py           weighted reciprocal-rank fusion
    reranker.py         provider-independent reranking contract
    reranking.py        retrieve-then-rerank composition
  model_clients/        chat, embedding, and reranker clients
  evaluation/           retrieval metrics and pinned answer-eval adaptation
  runners/              corpus and chunk build entrypoints
```

## Core Types

`DocumentChunk` is the persisted chunk schema. It owns citation and source
fields such as `chunk_id`, `doc_id`, `source_path`, `heading_path`, document
and chunk hashes, and strict absolute source offsets.

`Passage` is the retrieval DTO:

```python
Passage(
    id=chunk_id,
    text=chunk_text,
    title=document_title,
    metadata=complete_chunk_metadata,
)
```

`Passage.id` is the canonical chunk identifier. It equals the persisted
`DocumentChunk.chunk_id`; `Passage.metadata` does not duplicate `chunk_id`.
Retrieval, citation, and vector-store record IDs should all use `Passage.id`.

Retrievers depend on `Passage`, not corpus-specific classes. LangChain adapters
must round-trip `Passage.metadata` without dropping fields.

Formal Dense indexing derives `title_chunk_text_v1` from each Passage as
`title.strip() + "\n\n" + text`, with text-only fallback for an empty title.
This is an index-input view: retrieval results, citations, and persisted
`Passage.text` continue to expose the original chunk body.
`retrieval.embedding_inputs` implements this renderer. `retrieval.chunk_store`
loads `chunks.jsonl`, and `retrieval.chroma` hydrates Chroma result IDs from
that authoritative store. `retrieval.chroma_index` binds the Chroma index to
the exact chunks SHA256/count and embedding identity through a minimal
manifest.

The planned Dense retrieval boundary is:

```text
Chroma: chunk_id + vector ranking + minimal filter metadata
ChunkStore: authoritative Passage text, title, offsets, hashes, and provenance
```

Chroma's rendered `document` is never returned as citation content. A missing
ChunkStore ID is an integrity error, not a fallback case.

## Boundaries

- Corpus code creates stable document and chunk artifacts.
- ChunkStore exposes authoritative chunks by ID for retrieval hydration and
  future source lookup.
- Retrieval code ranks `Passage` objects.
- Model clients only construct external model capabilities.
- The answer evaluator owns the pinned rubric and correction flow; its GLM
  adapter owns only Chat Completions transport and safe traces.
- Runners orchestrate flows but do not own domain logic.
- Generated outputs, raw corpora, caches, and indexes stay Git ignored.
- The future Chroma index is a rebuildable, versioned derivative of the source
  and chunk artifacts.
- API serving remains read-only in V1; ingestion and synchronization are not
  target architecture responsibilities.

The previous scientific benchmark implementation is frozen in the external
archive. This repository does not preserve compatibility with its dataset
schemas, runners, prompts, or evaluation artifacts.
