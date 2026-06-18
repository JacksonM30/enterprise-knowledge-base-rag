# Enterprise Knowledge-base RAG

This repository implements a small, inspectable RAG system for enterprise and
internal knowledge-base scenarios.

The current corpus is a question-centered Confluence slice from
EnterpriseRAG-Bench. The active pipeline is:

```text
raw text -> document manifest -> chunks.jsonl -> retrieval -> reranking
```

Answer generation, citation evaluation, Chroma persistence, and FastAPI are
planned after the first retrieval artifact is stable.

## Current Capabilities

- Select and materialize a 75-document EnterpriseRAG mini corpus.
- Preserve stable document identity in a manifest without storing full text.
- Build overlapping chunks with stable citation IDs.
- Convert persisted chunks into a generic retrieval `Passage`.
- Run BM25, in-memory dense, hybrid, and optional Qwen3 reranking components.
- Preserve complete source and chunk metadata through retrieval.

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
```

Generated files remain ignored:

```text
outputs/enterprise_rag/mini_corpus_v0/manifest.jsonl
outputs/enterprise_rag/mini_corpus_v0/chunks.jsonl
```

## Verify

```bash
conda run -n LLM python -m unittest discover -s tests -v
conda run -n LLM python -m compileall -q src tests
```

API-backed dense retrieval and reranking require `DASHSCOPE_API_KEY`. Unit tests
use local fixtures or fake transports and do not make paid API calls.
