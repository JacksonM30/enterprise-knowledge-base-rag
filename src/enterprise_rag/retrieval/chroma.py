"""Persistent Chroma retrieval with authoritative ChunkStore hydration."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.chunk_store import ChunkStore
from enterprise_rag.retrieval.embedding_inputs import (
    TITLE_CHUNK_TEXT_V1,
    render_document_embedding_input,
)


DEFAULT_CHROMA_COLLECTION = "enterprise_rag"
DEFAULT_CHROMA_TOP_K = 20
DEFAULT_CHROMA_INSERT_BATCH_SIZE = 5_000


class ChromaDenseRetriever:
    """Persistent dense retriever that hydrates Chroma IDs from ChunkStore."""

    def __init__(
        self,
        *,
        vectorstore: Chroma,
        chunk_store: ChunkStore,
        top_k: int = DEFAULT_CHROMA_TOP_K,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self._vectorstore = vectorstore
        self.chunk_store = chunk_store
        self.top_k = top_k

    @classmethod
    def build(
        cls,
        *,
        chunk_store: ChunkStore,
        embedding_model: Embeddings,
        persist_directory: Path,
        collection_name: str = DEFAULT_CHROMA_COLLECTION,
        template_id: str = TITLE_CHUNK_TEXT_V1,
        top_k: int = DEFAULT_CHROMA_TOP_K,
        insert_batch_size: int = DEFAULT_CHROMA_INSERT_BATCH_SIZE,
    ) -> ChromaDenseRetriever:
        """Create and populate a local persistent Chroma collection."""
        if insert_batch_size <= 0:
            raise ValueError("insert_batch_size must be positive")
        passages = chunk_store.passages()
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=str(persist_directory),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        for start in range(0, len(passages), insert_batch_size):
            batch = passages[start : start + insert_batch_size]
            vectorstore.add_texts(
                texts=[
                    render_document_embedding_input(passage, template_id)
                    for passage in batch
                ],
                metadatas=[
                    _filter_metadata(passage.metadata) for passage in batch
                ],
                ids=[passage.id for passage in batch],
            )
        return cls(
            vectorstore=vectorstore,
            chunk_store=chunk_store,
            top_k=top_k,
        )

    @classmethod
    def load(
        cls,
        *,
        chunk_store: ChunkStore,
        embedding_model: Embeddings,
        persist_directory: Path,
        collection_name: str = DEFAULT_CHROMA_COLLECTION,
        top_k: int = DEFAULT_CHROMA_TOP_K,
    ) -> ChromaDenseRetriever:
        """Open an existing collection without embedding corpus passages."""
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=str(persist_directory),
            create_collection_if_not_exists=False,
        )
        return cls(
            vectorstore=vectorstore,
            chunk_store=chunk_store,
            top_k=top_k,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        effective_top_k = top_k if top_k is not None else self.top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be positive")

        documents_and_distances = self._vectorstore.similarity_search_with_score(
            query,
            k=effective_top_k,
        )
        results: list[RetrievalResult] = []
        for rank, (document, distance) in enumerate(
            documents_and_distances,
            start=1,
        ):
            if not document.id:
                raise ValueError(f"Chroma result at rank {rank} has no chunk ID")
            passage = self.chunk_store.get(document.id)
            results.append(
                RetrievalResult(
                    passage=passage,
                    score=float(distance),
                    rank=rank,
                    metadata={
                        "retriever": "chroma_dense",
                        "score_kind": "chroma_distance",
                    },
                )
            )
        return results

    def ids(self) -> set[str]:
        """Return all chunk IDs currently stored in Chroma."""
        records = self._vectorstore.get(include=[])
        return set(str(item) for item in records.get("ids", []))

    def count(self) -> int:
        """Return the number of records currently stored in Chroma."""
        return self._vectorstore._collection.count()


def _filter_metadata(metadata: dict) -> dict[str, str]:
    """Keep only scalar fields currently required for Chroma filtering."""
    return {
        key: str(metadata[key])
        for key in ("doc_id", "source_type")
        if metadata.get(key) is not None
    }
