"""Retrieval adapters."""

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.bm25 import BM25Retriever
from enterprise_rag.retrieval.dense import DenseRetriever
from enterprise_rag.retrieval.factory import build_retriever
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.passages import (
    load_chunk_passages,
    passage_from_chunk_record,
)
from enterprise_rag.retrieval.reranker import (
    RerankCallTrace,
    Reranker,
    RerankResponse,
)
from enterprise_rag.retrieval.reranking import (
    RerankingRetriever,
    RerankingRetrievalTrace,
)
from enterprise_rag.retrieval.types import Passage

__all__ = [
    "BM25Retriever",
    "DenseRetriever",
    "HybridRetriever",
    "Passage",
    "RerankCallTrace",
    "Reranker",
    "RerankResponse",
    "RerankingRetriever",
    "RerankingRetrievalTrace",
    "RetrievalResult",
    "build_retriever",
    "load_chunk_passages",
    "passage_from_chunk_record",
]
