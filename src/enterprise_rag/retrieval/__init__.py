"""Retrieval adapters."""

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.bm25 import BM25Retriever
from enterprise_rag.retrieval.chroma import ChromaDenseRetriever
from enterprise_rag.retrieval.chroma_index import (
    build_chroma_index,
    load_chroma_index,
    read_chroma_manifest,
)
from enterprise_rag.retrieval.chunk_store import ChunkStore
from enterprise_rag.retrieval.dense import DenseRetriever
from enterprise_rag.retrieval.embedding_inputs import (
    TITLE_CHUNK_TEXT_V1,
    render_document_embedding_input,
)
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
    "ChromaDenseRetriever",
    "ChunkStore",
    "DenseRetriever",
    "HybridRetriever",
    "Passage",
    "RerankCallTrace",
    "Reranker",
    "RerankResponse",
    "RerankingRetriever",
    "RerankingRetrievalTrace",
    "RetrievalResult",
    "TITLE_CHUNK_TEXT_V1",
    "build_retriever",
    "build_chroma_index",
    "load_chunk_passages",
    "load_chroma_index",
    "passage_from_chunk_record",
    "read_chroma_manifest",
    "render_document_embedding_input",
]
