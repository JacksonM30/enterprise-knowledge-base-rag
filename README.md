# Enterprise Knowledge-base RAG

[English README](README_EN.md)

这是一个针对企业知识库问答场景实现的 RAG 后端原型系统。项目使用
EnterpriseRAG-Bench 中的 Confluence 文档，重点不是做一个包装完整的聊天产品，而是
把企业知识库 RAG 的关键链路做成可复现、可分析、可评估的工程流程。

当前实现覆盖：

```text
Confluence 原始文档
-> 版本化数据清单
-> chunk 构建与完整性校验
-> BM25 / Chroma Dense / Hybrid retrieval comparison
-> Dense 检索产生 top 20 候选
-> Qwen3 重排 top 5
-> Qwen3.6 Plus answer generation
-> chunk 级引用
-> GLM-5.2 rubric evaluation
-> GPT-5.5 引用支持性复核
```

本仓库目前不是 production-ready enterprise RAG platform。它还没有实现上传、同步、
ACL、多租户、前端 UI 或 FastAPI 服务层。FastAPI 和 Docker 是后续 portfolio
enhancement，不是当前已完成能力。

## 项目亮点

- 固化 5,189 篇 Confluence 文档作为可复现实验语料。
- 生成 68,625 个带稳定 ID、source offsets、document hash 和 chunk hash 的 chunk。
- 对同一组 36 个核心问题比较 BM25、Chroma Dense 和 Hybrid retrieval。
- 选择 Dense 作为第一阶段检索器，因为它在 document-level recall@20 上表现最好。
- 使用 Qwen3 reranker 将 Dense top 20 重排为 final top 5。
- 使用 Qwen3.6 Plus 生成答案，并要求输出 `cited_chunk_ids`。
- 使用 EnterpriseRAG-Bench v1 rubric / GLM-5.2 judge 做 answer evaluation。
- 使用 GPT-5.5 High 对 citation support 和边界分歧做第二模型复核。
- 保存检索结果、重排结果、生成上下文、引用信息、评估记录和失败案例，支持后续分析。

## 评估结果

这些结果是项目内部的可复现评估，不是 EnterpriseRAG-Bench official leaderboard
score。

### 检索

| Method | Scope | Metric | Result |
|---|---:|---|---:|
| BM25 | 36 core questions | document-level recall@20 | 50.00% |
| Chroma Dense | 36 core questions | document-level recall@20 | 77.78% |
| Hybrid | 36 core questions | document-level recall@20 | 72.22% |

Dense 被选为 V1 第一阶段检索器。这里的 recall 是 **document-level**：只判断 gold
document 是否进入候选集，不等价于已经找到了 answer-bearing chunk。

### 重排

| Stage | Input / Output | Metric | Result |
|---|---|---|---:|
| Dense baseline | top 5 from Dense top 20 | document-level recall@5 | 63.89% |
| Qwen3 rerank | top 20 -> top 5 | document-level recall@5 | 75.00% |

### 答案与引用评估

| Track | Judge / Reviewer | Result |
|---|---|---:|
| Answer correctness | GLM-5.2 judge | 47.22% |
| Answer completeness | GLM-5.2 judge | 51.11% |
| Corrected document recall | GLM-5.2 judge | 61.11% |
| Citation support | GPT-5.5 High review | 44 / 49 supported |
| GLM/GPT correctness agreement | GPT-5.5 High review | 35 / 36 |

答案正确性指标仍然有限，因此当前项目重点不是追求单一回答分数，而是分析 RAG 链路中
的失败原因。这里更重要的结论是：项目能把错误拆开看，区分 candidate-pool miss、
reranking miss、同文档但非答案 chunk、引用不支撑答案、以及 conflicting documents
等问题。

## 项目关注的问题

很多 RAG demo 只展示“向量库 + prompt + answer”。这个项目更关注企业知识库里真正
会影响系统质量的部分：

- corpus 和 chunk 是否可复现；
- retrieval 选型是否有固定评测支撑；
- reranker 是否真的改善 final context；
- answer 是否能追溯到 chunk；
- citation 是否真的支撑答案；
- bad case 是检索问题、重排问题、上下文组织问题，还是生成问题。

因此，这个项目的重点不是堆功能名，而是保存检索、重排、生成和评估过程中的中间结果，
让每次运行可以复现，让失败原因可以被定位。

## 仓库结构

```text
configs/              EnterpriseRAG corpus configuration
data/raw/             ignored source archives and local corpus files
docs/                 roadmap, architecture, corpus, evaluation, and tasks
notebooks/            local inspection notebooks
outputs/              ignored manifests, chunks, indexes, and run artifacts
src/enterprise_rag/   corpus, retrieval, reranking, generation, evaluation
tests/                focused unit tests
third_party/          pinned EnterpriseRAG-Bench evaluator snapshot
```

早期 scientific RAG experiment 项目已经单独归档，不属于本仓库的维护范围。

## 环境配置

开发环境使用 Python 3.11 和本地 conda 环境 `LLM`。

```bash
conda activate LLM
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

embedding、reranking、generation 和 judge 的 API 调用需要配置 provider key，例如
`DASHSCOPE_API_KEY`。单元测试使用 fixture 或 fake transport，不会发起付费 API 调用。

## 复现关键产物

构建固定语料和 chunk：

```bash
conda run -n LLM python -m enterprise_rag.runners.pin_enterprise_rag_dataset
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_formal_corpus
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_formal_chunks
```

运行 retrieval comparison：

```bash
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

生成的语料、索引和评估产物会保存在 `outputs/` 下，并按设计不纳入 Git。

## 验证

```bash
conda run -n LLM python -m unittest discover -s tests -v
conda run -n LLM python -m compileall -q src tests
```

## 当前范围与限制

已实现：

- full Confluence corpus materialization;
- chunking and provenance-preserving metadata;
- BM25, Chroma Dense, and Hybrid retrieval comparison;
- persistent Chroma Dense index;
- Qwen3 reranking;
- answer generation with chunk citations;
- GLM-based answer evaluation;
- GPT-based citation support review.

尚未实现：

- FastAPI serving layer;
- Docker setup;
- document upload or synchronization;
- ACL filtering;
- frontend UI;
- source types beyond Confluence;
- Query Rewrite, HyDE, multi-query, or decomposition.

下一步最有价值的工程补充是 read-only FastAPI 层，包括 `/health`、`/chat`、
`/sources/{chunk_id}` 和 `/eval`。
