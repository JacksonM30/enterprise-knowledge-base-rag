# Architecture

## Active Flow

```text
EnterpriseRAG release archives
  -> question-centered mini corpus
  -> raw .txt source files
  -> document manifest
  -> chunks.jsonl
  -> Passage[]
  -> BM25 / dense / hybrid retrieval
  -> optional reranker
  -> retrieval artifacts
```

The source files remain the source of truth. The manifest records identity and
location. `chunks.jsonl` is the downstream retrieval input.

## Package Structure

```text
src/enterprise_rag/
  corpus/
    enterprise_rag.py   mini-corpus extraction and manifest
    chunking.py         raw-text chunking and chunk records
  retrieval/
    types.py            generic Passage DTO
    passages.py         chunks.jsonl adapter
    base.py             Retriever and RetrievalResult
    bm25.py             lexical retrieval
    dense.py            in-memory vector retrieval
    hybrid.py           weighted reciprocal-rank fusion
    reranker.py         provider-independent reranking contract
    reranking.py        retrieve-then-rerank composition
  model_clients/        chat, embedding, and reranker clients
  runners/              corpus and chunk build entrypoints
```

## Core Types

`DocumentChunk` is the persisted chunk schema. It owns citation and source
fields such as `chunk_id`, `doc_id`, `source_path`, `heading_path`, and
`content_hash`.

`Passage` is the retrieval DTO:

```python
Passage(
    id=chunk_id,
    text=chunk_text,
    title=document_title,
    metadata=complete_chunk_metadata,
)
```

Retrievers depend on `Passage`, not corpus-specific classes. LangChain adapters
must round-trip `Passage.metadata` without dropping fields.

## Boundaries

- Corpus code creates stable document and chunk artifacts.
- Retrieval code ranks `Passage` objects.
- Model clients only construct external model capabilities.
- Runners orchestrate flows but do not own domain logic.
- Generated outputs, raw corpora, caches, and indexes stay Git ignored.

The previous scientific benchmark implementation is frozen in the external
archive. This repository does not preserve compatibility with its dataset
schemas, runners, prompts, or evaluation artifacts.
