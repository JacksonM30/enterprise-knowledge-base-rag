# Evaluation

## Goal

Evaluation should identify whether failures come from corpus coverage,
chunking, retrieval, generation, or citations. Every aggregate metric must be
traceable to inspectable per-question artifacts.

## First Retrieval Evaluation

The selected EnterpriseRAG questions currently provide expected document IDs,
not gold chunk IDs. The first baseline therefore evaluates:

- document recall@1, @3, @5, and @10;
- first relevant document rank and MRR;
- retrieved chunk and document IDs;
- retrieval latency;
- question type breakdown;
- manually reviewed misses.

Chunk-level recall should not be claimed until chunk labels are reviewed.

## Answer and Citation Evaluation

After answer generation exists, add:

- answer correctness using a reviewed answer or rubric;
- citation validity: cited IDs exist in retrieved context;
- citation document hit: cited chunks belong to expected documents;
- citation support judged manually or with a reviewed rubric;
- retrieval, reranking, generation, and total latency.

## Artifact Direction

```json
{
  "schema_version": "enterprise_retrieval_v0",
  "question": {
    "id": "qst_0011",
    "text": "Question",
    "type": "basic",
    "expected_doc_ids": ["dsid_x"]
  },
  "run": {
    "retriever": "bm25",
    "top_k": 10
  },
  "retrieved_passages": [],
  "metrics": {
    "document_recall_at_5": true,
    "first_relevant_rank": 2
  },
  "latency_ms": 0,
  "error": null
}
```

Retrieved passage records must preserve `passage_id`, `doc_id`, title, text,
complete passage metadata, retrieval score, rank, and retriever metadata.

## Bad-case Categories

- `corpus_missing`
- `chunking_issue`
- `retrieval_miss`
- `ranking_issue`
- `generation_error`
- `citation_invalid`
- `citation_unsupported`
- `ambiguous_question`
- `latency_issue`

Start with the 25 selected questions. Expand toward 50-100 only after artifacts
are easy to inspect and the labels are trustworthy.
