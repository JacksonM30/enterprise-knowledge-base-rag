# T-007：基于 Reranked Top-5 的答案生成

## Summary

实现一套可追溯、可校验、兼容官方评测的答案生成流程。复用归档项目中成熟的 prompt/parser/artifact 模式，但不复用 PubMedQA/SciFact schema。

首次 Smoke 使用 `enterprise_qa_qwen_v1`：`qwen3-8b`、temperature 0、thinking off、max 1024 tokens。受控模型复查只把 profile 改为 `enterprise_qa_qwen36_plus_v1`（稳定别名 `qwen3.6-plus`），其余参数和 Prompt V1 不变。输入固定为 T-010 保存的 reranked top-5，不重新检索、重排或去重。

## Prompt And Parsing

- 新增唯一 Prompt：`enterprise_qa_json_v1`。
- 模型只输出：
  ```json
  {"answer": "...", "cited_chunk_ids": ["chunk_id"]}
  ```
- Prompt 规则：
  - 只能使用提供的五个 chunks。
  - 选择“最小但完整”的 chunk 集合，联合支持 answer 中每个事实。
  - 不输出分析过程、document IDs、Markdown 或额外 JSON 字段。
  - Citation 必须逐字复制输入的 chunk ID。
  - Context 不足时固定回答：
    `The provided context does not contain enough information to answer this question.`
  - Context 不足时 citations 必须为空；正常回答必须至少引用一个 chunk。
- Context renderer 使用稳定边界：
  ```text
  --- BEGIN CHUNK rank=1 ---
  chunk_id: ...
  title: ...
  text:
  ...
  --- END CHUNK rank=1 ---
  ```
- Prompt 中不包含 `doc_id`、gold answer、expected docs 或 answer facts。
- Parser 允许去除一层 Markdown JSON code fence，但随后严格要求：
  - JSON object 且只有 `answer`、`cited_chunk_ids`；
  - answer 是非空字符串；
  - citations 是无重复的字符串列表；
  - 每个 citation 都属于输入 top-5；
  - unsupported 固定文案与空 citations 双向一致。
- 不做 JSON repair、模型重试或 fallback；原始输出和错误完整保留。
- Validator 只证明结构和 citation ID 合法，不声称 cited text 真正支持答案；support 由 T-023 的 GPT-5.5 High 第二模型复核检查。

## Runner And Artifacts

- 新增 `run_formal_generation`，支持 `--mode smoke|full`。
- Preflight 在创建模型前验证：
  - source 是成功的 36 题正式 Qwen3 reranking artifact；
  - 每题恰好有五个 reranked chunks；
  - source 无错误、question IDs 唯一、rank 连续；
  - source SHA-256 与运行 metadata 被记录；
  - output directory 不存在，禁止覆盖。
- 每题 artifact 保存：
  - question ID/text/type/source types，不复制 gold labels；
  - 完整 top-5 chunk records；
  - `context_chunk_ids` 和按首次出现去重的 `context_document_ids`；
  - prompt definition、实际 rendered messages；
  - raw model output、parsed answer、`cited_chunk_ids`；
  - 从 citations 稳定派生的 `cited_document_ids`；
  - model/profile/prompt version、source path/hash；
  - generation latency、token usage、request ID；
  - parse、provider、citation validation error。
- 单题失败后继续其他题；失败题没有伪造 answer/citations。
- JSONL 按题逐条写入，保留已完成调用；不实现断点恢复。已有输出目录要求人工检查后移动或删除。
- Summary 只报告结构性事实：成功/失败、unsupported、citation 数量、invalid citation、tokens 和 latency；T-007 不报告 answer accuracy。

## Official Compatibility

- 成功运行额外导出官方 JSONL：
  ```json
  {"question_id": "...", "answer": "...", "document_ids": ["..."]}
  ```
- `document_ids` 使用按 citation 顺序去重的 `cited_document_ids`，不使用全部 context documents。
- 原因：官方 evaluator 直接以提交的 `document_ids` 对比 `expected_doc_ids`，计算 document recall 和 invalid extra documents；answer 则独立评 correctness 与 answer-fact completeness。[官方格式说明](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/main/answer_evaluation/README.md)，[pinned v1 evaluator](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/56ba6a62cb66bf0a68ff995b1c423680980bf70a/src/scripts/answer_evaluation/metrics_based_eval.py)
- 只有全部选中问题均生成并通过结构校验时才写官方 export，避免官方脚本静默跳过失败行。
- T-007 只生成兼容文件；真正运行官方 evaluator、独立 judge 和 citation-support 评测属于 T-023。

## Smoke And Full Run

- 固定五题：
  - `qst_0011`：简单单事实命中，检查简答与最小 citation。
  - `qst_0013`：10 个 answer facts、五个同文档 chunks，检查联合证据。
  - `qst_0016`：gold document 未进入候选池，检查相似文档下的拒答/误答；不预设必须拒答，因为候选文档可能仍包含有效事实。
  - `qst_0183`：复杂 semantic、多项阈值且混入近似文档，检查完整性与抗干扰。
  - `qst_0327`：intra-document reasoning、五个同文档 chunks，检查多 chunk citation 与 document ID 去重。
- Smoke 后逐题人工检查 answer、引用文本、unsupported 行为、官方 export、usage 和错误。
- 离线实现完成后先暂停，取得明确批准再执行五次付费 Smoke。
- Smoke 通过后再次批准完整 36 题；不自动连续执行。
- T-007 完成条件：36 条都有可检查 artifact；成功答案保持严格结构，provider、parse 或 citation 失败可以显式保留并交由 T-023 固定计入完整分母。

## Test Plan

- Renderer 输出稳定，且不泄露 doc ID、gold answer、expected docs 或 answer facts。
- Parser 覆盖合法 JSON、code fence、额外字段、空 answer、重复/越界 citations 和 unsupported 一致性。
- Artifact 测试验证 context/cited chunk IDs 与 document IDs 的稳定派生。
- 官方 export 验证 document IDs 来自 citations，而不是全部 top-5。
- Fake model 测试正常回答、拒答、provider error、parse error，并确认后续题继续。
- Preflight 拒绝错误 source、非五条 context、重复 question ID 和已有输出目录。
- 完整测试套件与 `git diff --check` 通过，并在付费调用前提交离线 checkpoint。

## Assumptions

- 不做 Prompt A/B、evidence summary、support status、chain-of-thought 或答案修复。
- 不在生成阶段修改重复 chunks；其影响保留给 T-023 分析。
- Gold labels 只供 Smoke 后人工核验和 T-023 使用，绝不进入模型 messages。

## First Smoke Checkpoint (2026-06-28)

The fixed five-question smoke run completed all provider calls but did not pass
the full-run gate:

- Four records passed structural and citation validation; `qst_0013` failed
  citation validation because the model cited `chunk_0004`, which was in the
  Dense top 20 but not the supplied reranked top five. No official export was
  written.
- The run used 7,899 total tokens. Mean generation latency was about 3.15
  seconds and maximum latency was about 6.59 seconds.
- `qst_0011` was a clean answer with direct support.
- `qst_0016` confidently followed a plausible distractor and answered 90 days
  while the missing gold document says 30 days. This remains a candidate-pool
  retrieval failure, not a parser defect.
- `qst_0183` answered the requested primary thresholds correctly but added
  unrelated canary thresholds from a second document. This is a generation
  focus/support bad case for later prompt review and T-023.
- `qst_0327` correctly identified TGU and EU but could not provide the requested
  Confluence path. The answer-bearing `chunk_0011` from the gold document was
  absent from the Dense top 20, demonstrating that gold-document recall does
  not guarantee answer-bearing chunk coverage.

Artifacts:

```text
outputs/enterprise_rag/generation/formal_qwen3_8b_smoke_v1/results.jsonl
outputs/enterprise_rag/generation/formal_qwen3_8b_smoke_v1/summary.json
```

Decision gate: do not run all 36 questions from this checkpoint. First rerun the
same five questions with `qwen3.6-plus` while preserving Prompt V1, retrieval,
reranking, top five, and validators. This isolates whether the citation and
answer-focus failures are mainly caused by the 8B generator. Introduce a
versioned Prompt V2 only if the stronger model retains those failures.

## Qwen3.6 Plus Smoke Checkpoint (2026-06-28)

The controlled rerun changed only the model profile to
`enterprise_qa_qwen36_plus_v1`, using the provider alias `qwen3.6-plus`. It
passed the model-selection gate:

- All five records passed parsing and citation validation, and the complete
  official export was written.
- `qst_0013` retained the correct two-stage answer and replaced the guessed
  out-of-context citation with the supplied `chunk_0008`; all three citations
  were valid and jointly covered the answer.
- `qst_0183` used only the gold PRD chunk and no longer added the unrelated
  canary thresholds from a distractor document.
- `qst_0016` still answered 90 days from the supplied distractor because the
  30-day gold document was absent from Dense top 20.
- `qst_0327` still answered only TGU/EU and stated that the Confluence path was
  missing because the answer-bearing gold-document chunk was absent from Dense
  top 20.
- The run used 8,098 total tokens. Mean generation latency was about 3.92
  seconds and maximum latency was about 7.06 seconds, compared with about 3.15
  and 6.59 seconds for the 8B smoke.

Artifacts:

```text
outputs/enterprise_rag/generation/formal_qwen36_plus_smoke_v1/results.jsonl
outputs/enterprise_rag/generation/formal_qwen36_plus_smoke_v1/summary.json
outputs/enterprise_rag/generation/formal_qwen36_plus_smoke_v1/official_answers.jsonl
```

Decision: use `enterprise_qa_qwen36_plus_v1` with Prompt V1 for the formal
36-question run. Prompt V2 is not required before that run. Retrieval-caused
wrong or partial answers remain visible evaluation cases for T-023; generation
must not repair them with gold labels or hidden document expansion.

## Formal Run Checkpoint (2026-06-28)

The approved Qwen3.6 Plus run completed all 36 provider calls and met the
revised inspectable-artifact gate:

- 35 records passed parsing and citation validation.
- `qst_0190` returned the exact unsupported-answer sentence as bare text rather
  than the required JSON object. The provider call succeeded, but the strict
  parser correctly recorded one parse error.
- `qst_0190` is an existing Dense candidate-pool miss. Its refusal content was
  appropriate; only the output contract failed.
- No citation-validation or provider errors occurred. The 35 valid records
  contain five unsupported answers and 49 total citations.
- The run used 58,925 total tokens.
- No official export was written because the runner requires every selected
  question to pass structural validation.

Artifacts:

```text
outputs/enterprise_rag/generation/formal_qwen36_plus_v1/results.jsonl
outputs/enterprise_rag/generation/formal_qwen36_plus_v1/summary.json
```

Decision: preserve this failed record and do not silently convert its bare text
into JSON. All 36 questions have inspectable artifacts, so T-007 is complete.
T-023 keeps `qst_0190` in the evaluation denominator, bypasses judge-based
repair and document correction for it, and fixes its answer metrics at zero.
