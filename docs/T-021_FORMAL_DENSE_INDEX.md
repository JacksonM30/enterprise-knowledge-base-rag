# T-021: Formal Dense Index Build

## Purpose

Build one persistent Dense index over the frozen 68,625 formal Confluence
chunks. This task creates the reusable Dense retrieval asset; it does not
compare retrieval methods or tune retrieval parameters.

## Fixed Inputs

- chunks: `outputs/enterprise_rag/formal_v1/chunks.jsonl`
- questions: `outputs/enterprise_rag/formal_v1/core_questions.jsonl`
- index: `outputs/enterprise_rag/indexes/formal_dense_text_embedding_v4_d1024_v1/`
- model: `text-embedding-v4`
- dimensions: 1024
- document template: `title_chunk_text_v1`
- API batch size: 10 texts
- Chroma insertion batch size: 5,000 records
- candidate top-k: 20

The runner uses the synchronous text embedding API. At the current planning
price of CNY 0.5 per million input tokens, the estimated one-time build cost is
about CNY 7-9. CNY 15 leaves room for request retries.

## Command

The implementation and offline tests can be completed without a paid call.
Run the following command only after explicit approval:

```sh
conda run -n LLM python -m enterprise_rag.runners.build_formal_dense_index
```

Before creating the API client, the command verifies that both input files
exist, the chunks file contains exactly 68,625 records, three smoke questions
are available, and the target directory does not already exist.

The embedding client uses a 60-second request timeout and at most three SDK
retries for transient request failures. Authentication and request-validation
errors remain fatal.

## Success And Failure

Success requires all chunk IDs to be present in Chroma, a manifest written
after integrity checks, a clean reload, and top-20 results for the first three
core questions. The command prints a short summary with the index identity and
smoke results.

An embedding or index-build failure leaves no manifest, so the directory is
not loadable as a complete index. The runner does not delete, overwrite,
resume, or repair it. Inspect the error, then explicitly remove or move the
incomplete directory before starting a full rebuild.

If a smoke query fails after the manifest was written, the index has passed
structural validation but T-021 is not complete. Investigate the query error
without automatically rebuilding the corpus vectors.

## First Build Attempt

The first paid attempt on 2026-06-27 completed the embedding requests but
failed before persistence because LangChain passed all 68,625 records to one
Chroma upsert while the local Chroma limit was 5,461. The failed collection had
zero records and no manifest, so no vectors were recoverable. Chroma insertion
is now explicitly bounded to 5,000 records per call.

## Successful Build

The separately approved second build completed on 2026-06-27. It indexed all
68,625 chunks, wrote the manifest, reloaded the persistent collection, and
returned 20 passages for each of the three smoke questions. A separate local
check reopened Chroma without calling the embedding API and confirmed an
actual collection count of 68,625.

The resulting reusable index is:

`outputs/enterprise_rag/indexes/formal_dense_text_embedding_v4_d1024_v1/`

## Deferred

- Batch File embedding
- interrupted-run recovery
- incremental indexing and overwrite
- score thresholds
- performance tuning and detailed latency reporting
- BM25, Dense, and Hybrid comparison, which belongs to T-022
