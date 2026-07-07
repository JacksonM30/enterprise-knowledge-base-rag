# Tasks

This is the execution-control file for Enterprise Confluence RAG V1.

- `ROADMAP.md` defines phases and gates.
- `CONFLUENCE_V1.md` preserves the complete V1 design.
- `DECISIONS.md` records accepted decisions and open decision gates.
- A task marked `Plan required: yes` must receive a focused implementation
  plan before code or paid API work begins.

## Planned

### T-021: Build the formal Dense index

Status: done
Priority: P0
Phase: 4
Depends on: T-008C
Plan required: yes

Why now:
- A frozen corpus and validated persistence layer make one controlled full
  embedding run possible.

Result:
- Built and locally reloaded 68,625 records on 2026-06-27.
- The manifest records `text-embedding-v4`, 1024 dimensions,
  `title_chunk_text_v1`, and the frozen chunks hash.
- Three fixed smoke questions each returned 20 passages.

Done when:
- The user explicitly approves the paid run.
- The fixed formal-index runner passes preflight before creating the API client.
- All formal chunks are indexed with `text-embedding-v4`, 1024 dimensions, and
  the selected input template.
- The manifest is written only after count and integrity checks.
- Reload and query smoke tests succeed without document re-embedding.
- The final index identity and smoke-test result are recorded.

Do not:
- Do not silently append to, resume, overwrite, or rebuild an existing
  collection.
- Do not change corpus, chunking, model, dimensions, or template mid-run.
- Do not add detailed latency instrumentation or a resumable job system.

### T-022: Select the formal first-stage retriever

Status: done
Priority: P0
Phase: 5
Depends on: T-021
Plan required: yes

Why now:
- BM25, Dense, and Hybrid must be compared over the same formal corpus before
  reranking and generation.

Current result:
- All three formal methods completed 36/36 questions with exactly 20 original
  chunk candidates and no errors.
- Mean document recall@20 is BM25 `0.5000`, Dense `0.7778`, and Hybrid
  `0.7222`.
- Dense fixes 12 BM25 misses and regresses on 2; Hybrid fixes no Dense miss
  and regresses on `qst_0128` and `qst_0221` relative to Dense.
- Dense is selected as the V1 first-stage retriever. T-010 will rerank only its
  frozen top-20 candidates; see `T-022_FORMAL_RETRIEVER_SELECTION.md`.

Done when:
- All three methods run over the 36 core questions.
- All methods preserve and evaluate their original top-20 chunk candidates.
- Mean candidate document recall at 20 is the headline selection metric.
- Gold-document chunk hits, other top-k metrics, MRR, latency, and
  fixed/regressed questions remain available as diagnostic evidence.
- One first-stage retriever is selected with a written bad-case rationale.

Do not:
- Do not combine document coverage and gold chunk count into a custom score.
- Do not interpret repeated chunks from a gold document as verified answer
  evidence.
- Do not collapse mini and formal results.

### T-010: Evaluate Qwen3 reranking

Status: done
Priority: P1
Phase: 5
Depends on: T-022
Plan required: yes

Why now:
- The candidate retriever is fixed, so reranking can answer one clear
  question: whether top-20 candidates become a better final top five.

Current state:
- The formal runner reads the frozen Dense top-20 artifact without rerunning
  Chroma or embedding queries.
- Offline tests cover 20-to-5 mapping, fixed/regressed metrics, source
  validation, and explicit per-question failures without fallback.
- Five fixed smoke questions completed successfully with no errors. Recall@5
  moved from `0.60` to `1.00`, with two fixes and no regressions; this selected
  sample is integration evidence, not the final quality estimate.
- The complete run finished 36/36 questions without errors. Recall@5 improved
  from `0.6389` to `0.7500`, with four fixes and no regressions; MRR improved
  from `0.5380` to `0.6829`.
- Eight questions remain candidate-pool misses and `qst_0221` remains an
  eligible-but-missed case. The reranked top five is fixed for T-007; see
  `T-010_QWEN3_RERANKING.md`.

Done when:
- Three to five paid calls are inspected before the complete run.
- All 36 core questions pass the selected retriever's original top 20 chunks
  to the reranker and compare them with the final top five.
- Candidate and final records preserve document coverage and gold-document
  chunk hits without deduplicating or backfilling either ranked list.
- Artifacts preserve rank changes, latency, token usage, request ID, and
  failures.
- Candidate-pool misses, reranking regressions, and same-document chunk
  concentration are distinguished.

Do not:
- Do not rerank BM25, Dense, and Hybrid separately.
- Do not optimize for gold-document chunk count as if it were evidence recall.
- Do not enable silent fallback in formal evaluation.

### T-007: Generate answers with chunk citations

Status: done
Priority: P1
Phase: 6
Depends on: T-010
Plan required: yes

Why now:
- The final retrieval context is fixed and can support a reproducible answer
  loop.

Current checkpoint:
- The offline runner and validation suite are implemented in commit `64d9b2c`.
- The first five-question smoke completed 4/5 valid records. `qst_0013`
  produced an out-of-context citation ID, so no official export was written and
  the 36-question run remains blocked.
- Manual inspection also preserved one candidate-pool wrong answer
  (`qst_0016`), one answer with unrequested distractor details (`qst_0183`),
  and one missing answer-bearing chunk despite a gold-document hit
  (`qst_0327`). See `T-007_ANSWER_GENERATION.md`.
- The next controlled smoke keeps Prompt V1 and the exact contexts fixed while
  changing only the model from `qwen3-8b` to `qwen3.6-plus`. Prompt V2 remains
  deferred unless the stronger model repeats the citation or focus failures.
- The controlled Plus smoke passed 5/5 with a complete official export. It
  fixed the out-of-context citation on `qst_0013` and removed the distractor
  details on `qst_0183`; retrieval-caused failures on `qst_0016` and
  `qst_0327` remained. `enterprise_qa_qwen36_plus_v1` is selected for the
  formal run, which still requires explicit approval.
- The approved formal run completed 36 provider calls and produced 35 valid
  records. `qst_0190` returned the correct unsupported sentence as bare text
  instead of JSON, causing one preserved parse error.
- T-007 accepts that explicit failure without repair. All 36 questions have
  inspectable artifacts; T-023 keeps `qst_0190` in its denominator and forces
  its answer metrics to zero.

Done when:
- All 36 core questions have inspectable artifacts; provider, parse, and
  citation failures remain explicit rather than being silently repaired.
- The final top-five chunks are passed unchanged as generation context.
- Records preserve context, retrieval/rerank trace, cited chunk IDs, unique
  cited source document IDs, prompt/model version, and stage latency.
- Citation IDs are constrained to supplied context.
- Three to five examples are inspected before the complete paid run.

Do not:
- Do not change the retrieval pipeline during generation evaluation.
- Do not treat a cited gold document as proof that the cited chunk supports the
  answer.
- Do not hide parse or provider failures.

### T-023: Evaluate answers and citations with two tracks

Status: done
Priority: P1
Phase: 6
Depends on: T-007
Plan required: yes

Why now:
- Portfolio claims require evidence beyond retrieval recall.

Current checkpoint:
- T-007 is closed with 35 valid generation records and one preserved
  `qst_0190` format failure.
- The immutable EnterpriseRAG-Bench snapshot, GLM-5.2 streaming adapter, pinned
  evaluator adaptation, formal runner, and four boundary tests are implemented.
- Offline preparation produced 36 unique answer rows, one forced-zero failure,
  and a verified 55-document source map.
- The complete repository suite passes 110 tests. A one-request live transport
  smoke confirmed default thinking, separate `reasoning_content` and final
  `content`, valid final JSON, request ID/usage capture, and no reasoning
  persistence.
- The fixed five-question evaluation smoke passed with 24 error-free judge
  traces, complete hash validation, no persisted reasoning, and the expected
  forced-zero behavior for `qst_0190`. Three answers were judged correct;
  `qst_0016` remained wrong after the original gold documents were confirmed.
  These selected-sample metrics are integration evidence only.
- The runner now atomically reserves `smoke/full` before the first judge call,
  so a repeated process fails before spending on duplicate requests. The full
  repository suite passes 110 tests with this fix.
- The complete 36-question GLM evaluation finished with correctness `47.22%`,
  completeness `51.11%`, document recall `61.11%`, two corrected questions,
  one preserved pipeline failure, and 202 error-free judge traces. All artifact
  hashes match and no reasoning content was persisted.
- GPT-5.5 High completed the separate 36-record citation/final review. It
  judged 16/36 answers correct, assigned mean completeness `54.53%`, reviewed
  all 49 generated citations, and marked 44 as supported.
- GPT and GLM agree on answer correctness for 35/36 questions. The only
  correctness disagreement is `qst_0128`; `qst_0338` instead exposes a GLM
  completeness inconsistency. T-023 is complete.

Done when:
- The pinned EnterpriseRAG-Bench v1 evaluator is adapted only at the model
  transport and artifact boundaries, using GLM-5.2 as the independent judge.
- The official correctness, completeness, document-recall, invalid-extra-doc,
  and complete document-correction flow covers all 36 records.
- `qst_0190` remains an explicit generation-format failure and scores zero.
- Original and corrected gold labels, judge traces, errors, and full-denominator
  aggregates are inspectable.
- GPT-5.5 High reviews citation support and final answers over all 36 records as
  a separately reported second-model check.
- Results are labeled `EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge`, not as
  official leaderboard scores or human evaluation.

Do not:
- Do not use the answer-generation profile as its own judge.
- Do not redesign the pinned official metric formulas or silently replace its
  document-correction behavior.
- Do not use answer quality to retroactively label retrieved chunks as gold
  evidence.
- Do not report unsupported aggregate accuracy.

### T-028: Prepare Resume Release V0

Status: done
Priority: P0
Phase: public release
Depends on: T-023
Plan required: yes

Why now:
- The first priority is a GitHub link and resume-ready project description, not
  another paid experiment.

Result:
- README now defaults to Chinese and links to a separate English version.
- The public project story emphasizes the implemented enterprise RAG pipeline:
  full Confluence corpus, audited chunks, Chroma Dense retrieval, reranking,
  answer generation, citation tracing, and layered evaluation.
- Retrieval metrics are explicitly labeled as document-level recall.
- Low answer correctness is kept as an evaluation result and limitation, not as
  the primary project headline.
- FastAPI, Docker, Query Rewrite, HyDE, and expanded question coverage are
  recorded as future work rather than implemented capabilities.
- Validation passed with 116 unit tests, `compileall`, `git diff --check`, and
  a light secret scan.

Done when:
- README is accurate for GitHub visitors.
- ROADMAP and TASKS no longer imply T-024/T-027 block the first resume release.
- Portfolio wording gives concise resume and interview positioning.
- Tests and repository checks pass before commit.

Do not:
- Do not claim FastAPI, Docker, upload, ACL, frontend, Query Rewrite, HyDE, or
  full EnterpriseRAG-Bench coverage as implemented.
- Do not present project metrics as official leaderboard results.

### T-024: Expand retrieval to all Confluence-only questions

Status: todo
Priority: P3
Phase: 7
Depends on: T-023
Plan required: yes

Why later:
- The core single-gold loop is stable, but expanding to the remaining
  Confluence-only questions is a multi-document evaluation extension. It is not
  required for the first resume/GitHub release.

Done when:
- Every question in the pinned revision whose `source_types` is exactly
  Confluence is selected and versioned.
- Questions are classified by gold-document availability and question type.
- Multi-gold recall, all-required-document, and no-gold behavior are handled
  without assigning meaningless retrieval recall.
- Results are reported separately by type and by core/expanded set.

Do not:
- Do not merge expanded scores into the core headline result.
- Do not include questions that require another source type.

### T-027: Answer all remaining Confluence-only questions

Status: todo
Priority: P3
Phase: 7
Depends on: T-023, T-024
Plan required: yes

Why later:
- The 36-question core validates the answer and citation workflow. Answering
  the remaining Confluence-only questions is useful, but it should not delay
  the first public project link.

Done when:
- Every remaining Confluence-only question produces an answer artifact or an
  explicit provider/pipeline error.
- Gold answers, answer facts, no-gold semantics, citations, model/prompt
  versions, and latency are preserved where applicable.
- Automatic evaluation runs over all expanded records.
- Human review covers all disagreements and failures plus representative
  examples from every question type.
- Core and expanded answer results remain separately reported.

Do not:
- Do not claim complete EnterpriseRAG question coverage.
- Do not include mixed-source questions without indexing their required
  corpora.

### T-025: Add the read-only FastAPI

Status: todo
Priority: P1
Phase: 8
Depends on: T-023
Plan required: yes

Why now:
- The selected fixed pipeline can be exposed without introducing ingestion and
  synchronization behavior.

Done when:
- `/health`, `/chat`, `/sources/{chunk_id}`, and `/eval` are implemented.
- Startup validates the expected complete index manifest.
- API errors distinguish missing index, missing source, model failure, and
  invalid request.
- Swagger and curl smoke examples work.

Do not:
- Do not implement `/upload`, deletion, ACL filtering, or a frontend.

### T-026: Finish portfolio evidence

Status: todo
Priority: P2
Phase: 8
Depends on: T-025
Plan required: yes

Why now:
- After the README release checkpoint, the highest-value portfolio evidence is
  an API-backed demo surface and architecture/demo screenshots.

Done when:
- README includes setup, architecture, reproducible commands, results, claim
  boundaries, and limitations.
- Architecture and evaluation diagrams match the implemented system.
- Bad-case examples show corpus, chunking, retrieval, reranking, generation,
  and citation failures.
- Demo screenshots cover Swagger/chat, sources, and evaluation artifacts.

Do not:
- Do not claim support for unimplemented source types or upload.

## Done

### T-008C: Add simple index identity and lifecycle

Status: done

Result:
- Added a minimal Chroma index manifest written only after Chroma ID/count
  validation succeeds; manifest existence means the local index is complete.
- Manifest identity is limited to chunks SHA256/count, embedding model,
  dimensions, and `title_chunk_text_v1`.
- Loading rejects missing manifests, schema or identity mismatches, and Chroma
  ID/count drift before exposing retrieval.
- Existing index directories fail fast; interrupted embedding failures leave
  no manifest and cannot be loaded.
- No formal 68,625-chunk index or paid API run was created.

### T-008B: Add basic Chroma persistence

Status: done

Result:
- Added a read-only in-memory ChunkStore with strict JSONL loading, duplicate
  detection, ordered multi-get, and explicit missing-ID failures.
- Added a persistent Chroma dense retriever that indexes
  `title_chunk_text_v1`, stores only `doc_id` and `source_type` metadata, and
  hydrates result IDs back to authoritative Passages.
- A fresh retriever can reload the collection without embedding corpus
  passages; query text remains unchanged and Chroma distance/rank are
  preserved.
- Missing Chroma IDs fail without using rendered index text as citation
  fallback. Fake-embedding tests cover build, reload, hydration, and metadata.
- No formal corpus index, lifecycle manifest, Hybrid integration, or paid API
  run was created.

### T-008A: Implement the embedding input renderer

Status: done

Result:
- Added the versioned `title_chunk_text_v1` renderer as a pure retrieval
  utility.
- The renderer strips only title whitespace, preserves chunk body text exactly,
  and falls back to the body when title is empty.
- Unknown template IDs fail explicitly. Tests verify Passage immutability,
  rendered document input, and unchanged query input with recording fake
  embeddings.
- No chunk schema, BM25, DenseRetriever, mini cache, Chroma, or paid API
  behavior changed.

### T-020: Decide the embedding input contract

Status: done

Result:
- A deterministic stratified sample covered 10 of the 18 formal BM25 top-20
  misses: four basic, five semantic, and one intra-document reasoning question.
- Rough human inspection judged title context clearly useful in eight cases
  and not materially useful in two. This is design evidence, not a measured
  Dense recall improvement or a gold-label dataset.
- Formal Dense V1 will use `title_chunk_text_v1`:
  `title.strip() + "\n\n" + chunk_text`, with chunk text alone when title is
  empty.
- BM25 remains chunk-text-only. Template rendering and cache/index identity
  are deferred to T-008A and T-008C; no embedding API was called.

### T-019: Run full-corpus BM25

Status: done

Result:
- Local BM25 ran over 68,625 formal chunks and all 36 core questions with
  original top-20 chunk rankings; all questions completed without errors.
- Gold document recall was `0.2778` at 1, `0.4167` at 3 and 5, `0.4444` at 10,
  and `0.5000` at 20.
- Mean gold chunk hits at 20 was `0.6111`: 18 questions had no gold chunk, 15
  had one, two had two, and one had three.
- The run preserves repeated chunks in their original ranks. Document recall
  counts each gold document once, while gold chunk hits remain a diagnostic
  count rather than evidence recall.
- The 18 top-20 misses were listed and checked for artifact integrity only; no
  evidence-level labels or chunking changes were introduced.

### T-018: Implement and audit Chunking V1

Status: done

Result:
- Formal title exclusion with fixed recursive `1000/150` splitting produced
  68,625 chunks from all 5,189 documents.
- Strict absolute offsets, document hashes, chunk hashes, and stable ordinal
  IDs passed with zero integrity errors; repeated builds produced chunks
  SHA256 `b65a2a188b06a87a578674f803f3dc2a62a47a968f3b77c1843cc8fd89f7f27d`.
- The deterministic 18-document review sample found no title leakage, content
  loss, or offset defect. Low-frequency short boundary fragments remain an
  explicit observation; T-019 did not provide evidence to merge or retune them.

### T-017: Build the full Confluence manifest

Status: done

Result:
- The verified `v1.0.0` archives materialize 5,189 unchanged local `.txt`
  sources and a deterministic manifest without embedded document text.
- Records preserve document identity, title, source location and hash, while
  the summary stores corpus/release identity and the archive registry once.
- Two full builds produced manifest SHA256
  `1e232f5db8d8a93df7c901e8d13bbda10bcc59de78cff0a8750c6d480ccf47a7`;
  all 36 core gold documents are present.

### T-016: Pin the formal dataset and core questions

Status: done

Result:
- Release `v1.0.0`, tag commit, two Confluence archives, and the 500-question
  release asset are pinned by URL, byte size, SHA256, and record count.
- Deterministic rules produce 36 core questions: 19 Basic, 15 Semantic, and 2
  Intra-Document Reasoning.
- All 36 unique gold documents exist in the verified 5,189-document archive
  set, and repeated runs produce identical artifact hashes.

### T-014: Run Mini Hybrid retrieval

Status: done

Result:
- The common runner now supports fixed `20 + 20 -> RRF -> top 10` Hybrid
  retrieval with complete component, cache, weight, and RRF provenance.
- The 25-query run reused the Dense corpus cache and produced R@5 `1.00`, R@10
  `1.00`, and MRR `0.8593`.
- Comparison artifacts against BM25 and Dense preserve metric changes plus
  passage/document ranking overlap and divergent cases.
- Results remain a 75-document implementation checkpoint, not formal method
  selection.

### T-015: Upgrade retrieval metrics to schema v1

Status: done

Result:
- Per-question and aggregate metrics now distinguish any-hit, gold-document
  recall fraction, and complete gold-document coverage.
- Comparison artifacts report hit, fractional-recall, and completion changes.
- Existing BM25/Dense rankings were migrated offline to v1 without model calls;
  all single-gold aggregate values retained their previous meaning.

### T-013: Commit the current retrieval foundation

Status: done

Result:
- Reviewed the Passage canonical ID, retrieval runner, document metrics,
  comparison artifacts, Dense embedding cache, tests, and related docs.
- Preserved generated corpora, retrieval outputs, and embedding caches as
  ignored local artifacts.
- All 35 unit tests, `compileall`, and `git diff --check` passed before commit.

### T-012: Run the mini in-memory Dense baseline

Status: done

Result:
- `text-embedding-v4`, 1024 dimensions, 25 questions, 1,036 passages.
- R@10 `1.00`, MRR `0.8428`; reusable local cache verified.

### T-006: Run the mini BM25 baseline

Status: done

Result:
- 25 questions, 1,036 passages, R@10 `0.88`, MRR `0.6924`.
- Three semantic vocabulary-mismatch misses motivated Dense comparison.

### T-011: Reset the repository around enterprise RAG

Status: done

Result:
- The scientific project was archived externally.
- `enterprise_rag` and the generic `Passage` became the active implementation.

### T-005: Implement the mini chunking baseline

Status: done

Result:
- Recursive character splitting at `1000/150`, stable chunk IDs, no custom
  merge, 1,036 chunks over 75 documents.

### T-004: Build the raw-text loader and manifest

Status: done

Result:
- Stable document identity and source hashes without storing full text in the
  manifest.

### T-003: Build the question-centered mini corpus

Status: done

Result:
- 25 gold documents plus 50 deterministic Confluence distractors.

### T-002: Select the mini core question set

Status: done

Result:
- 25 Confluence-only questions: 10 Basic, 13 Semantic, and 2 Intra-Document
  Reasoning.

### T-009: Add provider-independent reranking foundations

Status: done

Result:
- Generic reranker contract, DashScope Qwen3 adapter, retrieve-then-rerank
  composition, traces, and fake-transport tests.

### T-001: Record the EnterpriseRAG-Bench corpus decision

Status: done

Result:
- Active docs established the question-centered Confluence direction.

## Maintenance Rules

- Update status and dependencies when a task starts, completes, blocks, or
  changes.
- Do not execute a `Plan required: yes` task from a broad roadmap discussion.
- Paid API tasks require explicit user approval after their dependencies pass.
- Record newly discovered work instead of expanding the active task
  opportunistically.
- Keep completed implementation history concise; Git and artifacts preserve
  the detailed record.
