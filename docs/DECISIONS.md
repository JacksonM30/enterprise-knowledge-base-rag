# Decisions

This file records durable project decisions. Revisit a decision only when its
listed trigger occurs or the user explicitly reopens it.

## D-001: V1 Is Confluence-Only

Status: accepted

Decision:
- V1 uses the complete Confluence portion of EnterpriseRAG-Bench.
- Slack, Gmail, Jira, and other source types are outside V1.

Reason:
- A single source keeps corpus, chunking, questions, and evaluation
  interpretable while still providing 5,189 enterprise documents.

Revisit when:
- Confluence V1 is complete and a specific cross-source failure or product
  requirement justifies another source.

## D-002: V1 Is a Complete RAG System

Status: accepted

Decision:
- V1 includes retrieval, reranking, answer generation, chunk citations,
  evaluation, persistent indexing, a read-only API, and portfolio evidence.

Reason:
- Retrieval experiments alone do not demonstrate an end-to-end RAG workflow.

Revisit when:
- A blocking cost or dependency makes one layer infeasible and the user
  explicitly changes the delivery target.

## D-003: Use the Full Confluence Corpus

Status: accepted

Decision:
- The formal corpus uses all 5,189 Confluence documents from release `v1.0.0`.
- Results are described as Confluence-subset results, not full
  EnterpriseRAG-Bench leaderboard results.

Reason:
- The source archives are already local and the corpus is large enough to
  expose realistic retrieval competition without importing all 500K documents.

Revisit when:
- Release integrity cannot be verified or formal indexing exceeds local
  resource limits.

## D-004: Use a Core Set Before the Complete Confluence Set

Status: accepted

Decision:
- The 36 Confluence-only, single-gold questions form the core comparison set.
- The final V1 scope answers every question in the pinned question revision
  whose `source_types` is exactly Confluence.
- Remaining Confluence-only questions are added after the core loop, first for
  retrieval and then for answer generation.
- Questions requiring Confluence plus another source type remain outside V1.

Reason:
- Core questions support clean method comparison and complete second-model
  review.
  The expanded set demonstrates broader Confluence coverage but requires
  question-type-specific metrics.

Revisit when:
- Upstream question revision changes the qualifying question count or the
  project adds another source corpus.

## D-005: Separate Title from Body

Status: accepted

Decision:
- The first non-empty source line remains the document title.
- The title is removed from the body before splitting.
- Raw source files remain unchanged.

Reason:
- Full-corpus inspection found 961 title-only first chunks, which are not
  useful answer-bearing retrieval units.

Revisit when:
- A source record does not follow the documented title-first export format.

## D-006: Keep `1000/150` as the V1 Baseline

Status: accepted

Decision:
- Use recursive character splitting with `chunk_size=1000` and
  `chunk_overlap=150`.
- Do not run a broad chunk-parameter search.

Reason:
- The configuration is reproducible and already supports the working mini
  baseline. Internship value comes from failure diagnosis and system design,
  not unexplained parameter optimization.

Revisit when:
- Post-title-separation inspection or full BM25 bad cases show clear,
  repeated answer loss caused by chunk boundaries.

## D-007: Formal Dense Embeddings Include Document Title

Status: accepted

Decision:
- Formal Dense V1 uses embedding template `title_chunk_text_v1`:
  `title.strip() + "\n\n" + chunk_text`.
- An empty title falls back to the original chunk text.
- BM25 remains chunk-text-only.
- Persisted chunk text and citation text remain the original body; the
  title-prefixed text is an index input, not a replacement chunk schema.

Reason:
- A deterministic stratified inspection sampled 10 of the 18 formal BM25
  top-20 misses. Rough human labeling found clear document-level title signal
  in eight cases and little material benefit in two.
- Questions often named an artifact or document-level concept that appeared in
  the title but was not repeated in the local answer-bearing chunk.
- This supports a V1 engineering choice but does not measure Dense recall
  improvement, so no performance claim is attached to the 8/10 observation.

Implementation gate:
- T-008A must implement the renderer, and T-008C must include
  `title_chunk_text_v1` in collection and index-manifest identity before any
  formal embedding run.

Revisit when:
- Formal Dense results show repeated title-dominated false positives or no
  useful document-coverage improvement.
- A later controlled comparison provides stronger contradictory evidence.

## D-008: Chroma Precedes Formal Full Embedding

Status: accepted

Decision:
- Build and validate Chroma persistence before embedding the full corpus.
- Keep `chunks.jsonl` as the authoritative content store. Chroma returns ranked
  chunk IDs and scores, which a read-only ChunkStore hydrates into original
  Passages.

Reason:
- The 68,625 formal vectors need a reloadable local index rather than the
  existing small-corpus JSON cache.
- V1 writes the index manifest last; manifest existence means the local index
  is complete, and existing index directories fail fast. Interrupted-run
  recovery is deferred because its complexity is not required to demonstrate
  the persistence boundary.
- Separating vector index from content storage avoids duplicating complete
  chunk text and nested provenance in Chroma and gives `/sources/{chunk_id}` a
  reusable lookup boundary.

Tradeoff:
- If the formal paid build fails partway through, no manifest is written; the
  incomplete directory must be explicitly removed or rebuilt at a new path, and
  document embeddings may need to be paid for again.

Revisit when:
- Chroma proves incompatible with required metadata or local operation.

## D-009: One Formal Full-Corpus Embedding Run

Status: accepted

Decision:
- V1 budgets one approved full document-embedding build after corpus,
  chunking, embedding input, and persistence are frozen.

Reason:
- Embedding cost is small but repeated full runs add avoidable cost, time, and
  project confusion.

Revisit when:
- The formal run fails irrecoverably, or a verified defect invalidates the
  produced index.

## D-010: Rerank Only the Best Candidate Retriever

Status: accepted

Decision:
- Select the first-stage retriever by candidate document recall at 20.
- Evaluate Qwen3 reranking only on that candidate source.
- Dense is the selected V1 first-stage retriever: its formal recall@20 is
  `0.7778`, compared with Hybrid `0.7222` and BM25 `0.5000`.
- Use Qwen3's reranked top five as the fixed generation context. Over all 36
  questions it improves document recall@5 from `0.6389` to `0.7500` and MRR
  from `0.5380` to `0.6829`, with four fixes and no regressions.

Reason:
- Running reranking over BM25, Dense, and Hybrid separately adds experiment
  complexity without serving the main system-selection question.
- Hybrid fixes no Dense top-20 miss and regresses on `qst_0128` and
  `qst_0221`, so it provides no candidate-coverage advantage for reranking.

Revisit when:
- Candidate recall is tied and per-question evidence shows materially
  different candidate pools.

## D-011: Generate and Review All 36 Core Answers

Status: accepted

Decision:
- Generate answers for all core questions.
- Use GLM-5.2 as an independent judge with the pinned EnterpriseRAG-Bench v1
  rubric over all 36 questions.
- Use GPT-5.5 High in the web application for a separate all-item citation and
  final-answer review. Preserve cross-model disagreements and do not describe
  this as human evaluation.
- After the core workflow is stable, generate answers for all remaining
  Confluence-only questions in the pinned question revision.
- Run automatic evaluation over the expanded set; decide its second-model
  review scope after completing the core workflow.

Revisit when:
- API availability prevents completion or the core question revision changes.

## D-012: V1 API Is Read-Only

Status: accepted

Decision:
- Implement `/health`, `/chat`, `/sources/{chunk_id}`, and `/eval`.
- Do not implement `/upload` or a frontend.

Reason:
- Upload would require synchronization, deletion, BM25 rebuild, and index
  consistency behavior beyond the fixed-corpus V1 objective.

Revisit when:
- The fixed-corpus system is complete and upload becomes an explicit portfolio
  requirement.

## D-013: Use the Pinned Official Rubric with GLM-5.2

Status: accepted

Decision:
- Reuse the answer evaluator from EnterpriseRAG-Bench commit
  `56ba6a62cb66bf0a68ff995b1c423680980bf70a` rather than redesigning its
  prompts, consensus rules, correction flow, or metric formulas.
- Use `glm-5.2` through an OpenAI-compatible Chat Completions adapter as the
  independent judge. Persist final content and concise verdict reasons, but
  discard streamed `reasoning_content`.
- Execute complete document correction and retain original and corrected gold
  document IDs and answers.
- Label the result `EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge`; it is not
  an official GPT-5.4 leaderboard result.
- Use GPT-5.5 High separately for citation-support and final-answer review.

Reason:
- This keeps the metric definition comparable to the pinned benchmark while
  separating the Qwen3.6 Plus generator from its evaluator.
- Original/corrected labels expose score changes caused by judge correction,
  and the second model provides an independent support check.

Revisit when:
- The pinned evaluator cannot be adapted without changing metric semantics, or
  the GLM transport repeatedly fails its documented smoke test.

## D-014: Use Qwen3.6 Plus for Formal Answer Generation

Status: accepted

Decision:
- Use `enterprise_qa_qwen36_plus_v1`, backed by the provider alias
  `qwen3.6-plus`, for the 36-question T-007 generation run.
- Keep `enterprise_qa_json_v1`, thinking off, temperature 0, max 1024 tokens,
  and the frozen T-010 reranked top five unchanged.

Reason:
- On the same five inputs, Qwen3.6 Plus passed all structural and citation
  checks, fixed the 8B model's out-of-context citation, and avoided its
  distractor-driven answer expansion.
- The two remaining wrong or partial answers were caused by missing retrieval
  evidence and should remain visible for T-023 rather than being hidden by a
  generation-stage workaround.

Tradeoff:
- Mean smoke generation latency increased from about 3.15 to 3.92 seconds.
- The provider alias is convenient but may advance to a newer backend snapshot;
  each artifact must continue to preserve its model ID, request ID, date, and
  full prompt/context.

Revisit when:
- The formal run introduces repeated structural failures or a materially
  different model comparison is explicitly requested.
