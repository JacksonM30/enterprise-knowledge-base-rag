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
- [Pinned v1.0.0 release](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/tag/v1.0.0)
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

## Confluence Question Coverage and Mixed-Source Cost

The pinned 500-question revision divides by Confluence dependency as follows:

```text
Confluence-only questions                 64
Confluence plus one or more other sources 50
Questions with no Confluence dependency  386
```

The 64 Confluence-only questions are the complete V1 answer scope, not a
64-document fixture. Retrieval still runs over all 5,189 Confluence documents
and 68,625 formal chunks. The 36-question core is followed by 28 questions that
introduce more complex behavior. Across all 64, the type distribution is:

| Question type | Count |
| --- | ---: |
| Basic | 19 |
| Semantic | 15 |
| Completeness | 11 |
| Constrained | 11 |
| Miscellaneous | 3 |
| Intra-document reasoning | 2 |
| Project related | 2 |
| Conflicting info | 1 |

The additional 50 questions that mention Confluence are not ordinary extra QA
rows. They all require at least one other source: Jira appears in 26 questions,
Slack in 16, GitHub in 13, Google Drive in 12, Linear in 11, Gmail in 9, and
Fireflies in 3. Their types are 28 Project Related, 13 Conflicting Info, 5
Constrained, and 4 Completeness. Every question has 2-9 expected documents;
five require nine expected documents.

Answering all 50 against realistic retrieval competition would therefore
require seven new source contracts and nearly the entire released corpus:
approximately 497,000 documents when combined with Confluence. It would also
invalidate the fixed reranked top-five generation contract for questions that
need evidence from more than five documents. A full mixed-source expansion must
revisit source-specific parsing and metadata, index scale, cross-source score
behavior, dynamic context sizing, multi-document completeness, conflict
handling, and question-type-specific evaluation.

A question-centered mixed-source corpus containing gold documents and
controlled distractors can remain useful as an engineering fixture, but it
must not be described as full-benchmark retrieval. For V1, completing and
reviewing all 64 Confluence-only questions is stronger than partially answering
the 50 mixed-source questions without their required corpora. A later V2 may
add a bounded structured source such as Jira, or Jira plus GitHub, before
considering high-volume Slack and Gmail ingestion. This is a direction, not an
active V1 task or accepted V2 commitment.

## Pinned V1 Revision

The formal project input is now pinned to GitHub release `v1.0.0`, whose tag
points to commit:

```text
56ba6a62cb66bf0a68ff995b1c423680980bf70a
```

The release assets are verified against the tracked contract in
`configs/enterprise_rag_release_v1.json`:

| Asset | Size | SHA256 | Records |
| --- | ---: | --- | ---: |
| `confluence_slice_0001.zip` | 22,553,881 | `a79320d9...e2eb5` | 5,000 docs |
| `confluence_slice_0002.zip` | 883,322 | `ecb4e395...93024` | 189 docs |
| `questions.jsonl` | 764,927 | `f9524b91...47905` | 500 questions |

`questions.jsonl` is a release asset rather than a file in the tagged source
tree. The formal core is selected mechanically from that asset:

```text
source_types == ["confluence"]
expected_doc_ids count == 1
question_type in {basic, semantic, intra_document_reasoning}
```

This produces exactly 36 questions: 19 Basic, 15 Semantic, and 2
Intra-Document Reasoning. It preserves all 25 mini questions and adds 11. The
selection artifact has SHA256
`df214c1ee7c4c7e34ac26a3f3626146ae4ff35920792f9e715efdb7f2df443a1`.

Ignored outputs:

```text
outputs/enterprise_rag/formal_v1/core_questions.jsonl
outputs/enterprise_rag/formal_v1/core_questions_summary.json
```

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
