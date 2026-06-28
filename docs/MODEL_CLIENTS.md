# Model Clients

Model capabilities are separated by interface:

```text
chat model       messages -> generated text
embedding model  text -> vector
rerank model     query + candidate passages -> relevance ordering
```

## Chat

```python
from enterprise_rag.model_clients import get_llm, get_llm_profile

model = get_llm("qwen", temperature=0, max_tokens=1024)
model = get_llm_profile("enterprise_qa_qwen_v1")
```

Provider connection details live in `providers.py`. Stable project presets live
in `profiles.py`. API keys are read from environment variables.

## Embeddings

```python
from enterprise_rag.model_clients import get_embedding_model

embeddings = get_embedding_model(
    provider="dashscope",
    model="text-embedding-v4",
    dimensions=1024,
)
```

The current DashScope-compatible client uses `DASHSCOPE_API_KEY`, a batch size
of 10, and surfaces provider failures directly.

The EnterpriseRAG dense baseline uses `text-embedding-v4` with 1024 dimensions.
Corpus vectors are cached under `outputs/enterprise_rag/embedding_cache/`;
query embeddings are still requested for each run. The cache identity includes
the passage IDs and text hashes, model name, dimensions, provider, and endpoint.

## Reranking

```python
from enterprise_rag.model_clients import get_reranker
from enterprise_rag.retrieval import RerankingRetriever

reranker = get_reranker("dashscope")
retriever = RerankingRetriever(
    base_retriever=base_retriever,
    reranker=reranker,
    candidate_k=20,
    top_k=5,
)
```

`DashScopeReranker` calls the dedicated Qwen3 rerank endpoint. It is composed
with the project retrieval interface and is not passed into LangChain.

Use `retrieve_with_trace()` when artifacts need initial candidates, reranked
results, latency, token usage, request ID, and failure status. API errors surface
by default; `fallback_on_error=True` explicitly preserves first-stage order.

Formal T-010 evaluation does not rerun Dense retrieval. It restores the frozen
top-20 records from the T-022 artifact and calls the same `Reranker` interface,
ensuring that only second-stage ordering changes.

Do not hardcode API keys or silently fall back to another provider.
