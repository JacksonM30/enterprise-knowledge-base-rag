# Enterprise Knowledge-base RAG

[中文 README](README.md)

This repository implements an inspectable RAG backend prototype for enterprise
and internal knowledge-base scenarios. It uses the Confluence subset of
EnterpriseRAG-Bench and focuses on reproducible corpus construction,
retrieval/reranking comparison, grounded answer generation, citation tracing,
and layered evaluation.

The current pipeline is:

```text
Confluence raw text
-> versioned manifest
-> audited chunks
-> BM25 / Chroma Dense / Hybrid retrieval comparison
-> selected Dense top 20
-> Qwen3 reranking top 5
-> Qwen3.6 Plus answer generation
-> chunk-level citations
-> GLM-5.2 rubric evaluation
-> GPT-5.5 citation support review
```

This is not a production-ready enterprise RAG platform. Uploads,
synchronization, ACL filtering, multi-tenancy, frontend UI, FastAPI serving,
and Docker packaging are not implemented yet.

## Highlights

- Materialized 5,189 pinned Confluence documents.
- Built 68,625 chunks with stable IDs, source offsets, document hashes, and
  chunk hashes.
- Compared BM25, Chroma Dense, and Hybrid retrieval on the same 36 core
  questions.
- Selected Dense retrieval based on document-level recall@20.
- Applied Qwen3 reranking from Dense top 20 to final top 5.
- Generated Qwen3.6 Plus answers with explicit `cited_chunk_ids`.
- Evaluated answers with the EnterpriseRAG-Bench v1 rubric and a GLM-5.2
  judge.
- Reviewed citation support with GPT-5.5 High as a separate second-model audit.

## Results

These are reproducible project results, not official EnterpriseRAG-Bench
leaderboard scores.

| Track | Metric | Result |
|---|---|---:|
| BM25 retrieval | document-level recall@20 | 50.00% |
| Chroma Dense retrieval | document-level recall@20 | 77.78% |
| Hybrid retrieval | document-level recall@20 | 72.22% |
| Dense top 5 before rerank | document-level recall@5 | 63.89% |
| Qwen3 reranked top 5 | document-level recall@5 | 75.00% |
| Answer correctness | GLM-5.2 judge | 47.22% |
| Answer completeness | GLM-5.2 judge | 51.11% |
| Citation support | GPT-5.5 High review | 44 / 49 supported |

Answer correctness is not the main claim. The useful engineering result is the
inspectable failure analysis: candidate-pool misses, reranking misses,
same-document but wrong-chunk cases, unsupported citations, and conflicting
documents can be separated instead of being hidden behind one aggregate score.

## Setup

```bash
conda activate LLM
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

API-backed embedding, reranking, generation, and judge runs require provider
keys such as `DASHSCOPE_API_KEY`. Unit tests use fixtures or fake transports
and do not make paid API calls.

## Verify

```bash
conda run -n LLM python -m unittest discover -s tests -v
conda run -n LLM python -m compileall -q src tests
```

## Current Boundaries

Implemented:

- full Confluence corpus materialization;
- chunking with provenance-preserving metadata;
- BM25, Chroma Dense, and Hybrid retrieval comparison;
- persistent Chroma Dense index;
- Qwen3 reranking;
- answer generation with chunk citations;
- GLM-based answer evaluation;
- GPT-based citation support review.

Not implemented yet:

- FastAPI serving layer;
- Docker setup;
- document upload or synchronization;
- ACL filtering;
- frontend UI;
- source types beyond Confluence;
- Query Rewrite, HyDE, multi-query, or decomposition.
