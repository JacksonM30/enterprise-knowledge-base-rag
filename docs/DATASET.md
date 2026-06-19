# Dataset Reference

## EnterpriseRAG-Bench

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) is
the upstream dataset used by this project. It is a synthetic enterprise
knowledge corpus created by Onyx around a fictional AI inference company,
Redwood Inference.

The dataset is useful here because it models internal company knowledge rather
than public web search. It includes polished documentation alongside email,
chat, tickets, meetings, CRM records, and code collaboration data.

Official resources:

- [GitHub repository](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)
- [Hugging Face dataset](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench)
- [Latest release downloads](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/latest)
- [Generation methodology](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/main/methodology.md)
- [Leaderboard](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard)
- [Paper: arXiv:2605.05253](https://arxiv.org/abs/2605.05253)
- [MIT code license](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/main/LICENSE)

Information below was checked against the upstream README and methodology on
June 19, 2026.

## Dataset Scale

The released corpus contains slightly more than 500,000 documents and 500 core
questions. The approximate document distribution is:

| Source | Documents | Typical content |
| --- | ---: | --- |
| Slack | 275,000 | Internal channels and team discussions |
| Gmail | 120,000 | Management, sales, leadership, and employee email |
| Linear | 35,000 | Engineering, product, and design tickets |
| Google Drive | 25,000 | Shared files and collaborative documents |
| HubSpot | 15,000 | Sales CRM records |
| Fireflies | 10,000 | Internal and external meeting transcripts |
| GitHub | 8,000 | Pull requests and repository comments |
| Jira | 6,000 | Internal and customer-facing support tickets |
| Confluence | 5,000 | Wikis, runbooks, and polished documentation |

Downloads are available as `all_documents.zip` or source-specific archives
named `<source_type>_slice_<number>.zip`, with up to 5,000 documents per slice.

Documents are distributed as structured records rather than a ready-made
Markdown directory. The fields used by this project are:

```text
doc_id
source_type
title
content
```

The upstream data may contain additional source-specific metadata. Its
methodology also identifies `dataset_noise_document` on documents introduced or
modified by noise-generation steps.

## Question Set

The 500 core questions are divided into:

| Question type | Count | Retrieval challenge |
| --- | ---: | --- |
| Basic | 175 | Find a single ground-truth document |
| Semantic | 125 | Retrieve despite weak keyword overlap |
| Intra-document reasoning | 40 | Combine distant sections in one document |
| Project related | 40 | Aggregate related project documents |
| Constrained | 30 | Distinguish the one document satisfying all conditions |
| Conflicting info | 20 | Retrieve and reconcile contradictory documents |
| Completeness | 20 | Retrieve every required document |
| Miscellaneous | 20 | Find informal or loosely organized information |
| High level | 10 | Synthesize knowledge without one gold document |
| Info not found | 20 | Recognize that the corpus lacks the answer |

An additional 100 metadata-dependent questions are published in
`extra_questions.jsonl`. They are excluded from the main leaderboard because
their evaluation criteria differ.

Core question records provide:

```text
question_id
question_type
source_types
question
expected_doc_ids
gold_answer
answer_facts
```

`High Level` and `Info Not Found` questions do not have ordinary gold document
IDs. This matters when defining retrieval recall.

## Why It Is Useful

The dataset deliberately includes enterprise retrieval difficulties:

- internal terminology, project names, and organization-specific acronyms;
- realistic imbalance between high-volume chat and polished documentation;
- relationships among documents from different business systems;
- outdated, misplaced, near-duplicate, ambiguous, and conflicting content;
- questions requiring semantic retrieval, completeness, conflict handling, or
  abstention.

This supports a stronger portfolio story than a small clean-document demo. It
also permits retrieval evaluation because questions identify expected source
documents.

## Current Project Use

The project does not ingest or claim results over the complete benchmark. The
implemented v0 evaluation corpus is intentionally small and inspectable:

```text
25 Confluence-only questions
+ 25 expected documents
+ 50 deterministic Confluence distractors
= 75 raw text documents
```

The selected questions contain:

- 10 `Basic`;
- 13 `Semantic`;
- 2 `Intra-Document Reasoning`.

Every selected question has exactly one `expected_doc_id`. This lets the first
retrieval evaluation use document recall and MRR without pretending that
chunk-level gold labels exist.

The exact selection and corpus-build inputs live in:

```text
configs/enterprise_rag_confluence_v0.json
configs/enterprise_rag_mini_corpus_v0.json
```

See [CORPUS.md](CORPUS.md) for the local source, manifest, chunk, and retrieval
schemas. See [EVALUATION.md](EVALUATION.md) for current metrics and results.

The formal V1 direction is the complete 5,189-document Confluence source with a
36-question single-gold core set. After the core loop is stable, V1 expands to
answer every question in the pinned revision whose `source_types` is exactly
Confluence. This is still a Confluence-subset evaluation, not a full
500K-document or mixed-source benchmark run. See
[CONFLUENCE_V1.md](CONFLUENCE_V1.md).

## Limitations and Claim Boundary

- The corpus is synthetic and represents one fictional company. It is not a
  substitute for production validation on a real organization's data.
- The upstream records use a flattened JSON representation, which loses some
  native structure of email threads, chats, and other source systems.
- Large-scale LLM generation introduces formatting drift, weakly grounded
  personnel, repeated patterns, and long-tail errors.
- Generated conversations may be more focused and orderly than real workplace
  discussions.
- Gold documents reflect the benchmark annotation process; they are not proof
  that no other useful document exists.
- Results from the 75-document fixture must be described as mini-corpus
  results. Future 5,189-document results must be described as full-Confluence
  subset results, not EnterpriseRAG-Bench leaderboard results.

Future expansion should remain question-centered: select the evaluation
questions first, then add all required gold documents and controlled
distractors. Randomly sampling thousands of documents without ensuring gold
coverage would make retrieval metrics invalid.
