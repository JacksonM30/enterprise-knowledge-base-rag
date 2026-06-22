# Enterprise Knowledge-base RAG

This repository implements an inspectable RAG system for enterprise and
internal knowledge-base scenarios.

The current development fixture is a question-centered, 75-document Confluence
slice from EnterpriseRAG-Bench. The V1 target is the complete 5,189-document
Confluence corpus. The implemented pipeline is:

```text
raw text -> document manifest -> chunks.jsonl -> retrieval -> reranking
```

Answer generation, citation evaluation, Chroma persistence, and read-only
FastAPI remain planned work. See `docs/CONFLUENCE_V1.md`, `docs/DECISIONS.md`,
and `docs/TASKS.md` for scope and execution gates.

## Current Capabilities

- Select and materialize a 75-document EnterpriseRAG mini corpus.
- Materialize all 5,189 pinned Confluence documents with a deterministic,
  versioned manifest and complete archive provenance.
- Build 68,625 audited formal chunks with title exclusion, strict source
  offsets, and separate document/chunk hashes.
- Preserve stable document identity in a manifest without storing full text.
- Build overlapping chunks with stable citation IDs.
- Convert persisted chunks into a generic retrieval `Passage`.
- Run BM25, in-memory dense, hybrid, and optional Qwen3 reranking components.
- Preserve complete source and chunk metadata through retrieval.

The mini-corpus results validate the current implementation but are not formal
EnterpriseRAG-Bench or full-Confluence results.

## Layout

```text
configs/              EnterpriseRAG corpus configuration
data/raw/             ignored source archives and local corpus files
docs/                 roadmap, architecture, corpus, evaluation, and tasks
notebooks/            corpus inspection
outputs/              ignored manifests, chunks, and run artifacts
src/enterprise_rag/   corpus, retrieval, model clients, and runners
tests/                focused unit tests
```

The submitted scientific RAG experiment project is archived separately at:

```text
../../scientific-rag-evaluation-archive-2026-06-18/
```

## Setup

Python 3.11 and the local conda environment `LLM` are used for development.

```bash
conda activate LLM
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

## Build Local Corpus Artifacts

```bash
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_mini_corpus
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_chunks
conda run -n LLM python -m enterprise_rag.runners.pin_enterprise_rag_dataset
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_formal_corpus
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_formal_chunks
conda run -n LLM python -m enterprise_rag.runners.run_enterprise_retrieval
conda run -n LLM python -m enterprise_rag.runners.run_enterprise_retrieval \
  --retriever dense \
  --embedding-model text-embedding-v4 \
  --embedding-dimensions 1024 \
  --compare-bm25
conda run -n LLM python -m enterprise_rag.runners.run_enterprise_retrieval \
  --retriever hybrid \
  --compare-bm25 \
  --compare-dense
```

Generated files remain ignored:

```text
outputs/enterprise_rag/mini_corpus_v0/manifest.jsonl
outputs/enterprise_rag/mini_corpus_v0/chunks.jsonl
outputs/enterprise_rag/formal_v1/manifest.jsonl
outputs/enterprise_rag/formal_v1/manifest_summary.json
outputs/enterprise_rag/formal_v1/chunks.jsonl
outputs/enterprise_rag/formal_v1/chunks_summary.json
outputs/enterprise_rag/formal_v1/chunks_audit_sample.json
outputs/enterprise_rag/embedding_cache/
outputs/enterprise_rag/retrieval/
```

## Verify

```bash
conda run -n LLM python -m unittest discover -s tests -v
conda run -n LLM python -m compileall -q src tests
```

API-backed dense retrieval and reranking require `DASHSCOPE_API_KEY`. Unit tests
use local fixtures or fake transports and do not make paid API calls.
