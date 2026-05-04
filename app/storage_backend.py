"""Storage backend abstraction for pluggable vector storage."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    Modifier,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
import logging

logger = logging.getLogger(__name__)


@dataclass
class StorageConfig:
    """Configuration for a storage backend."""
    provider: str = "qdrant"
    url: str = "http://localhost:6333"
    collection: str = "baseline_rag"
    vector_size: int = 384
    top_k: int = 5
    score_threshold: float = 0.0
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "sparse"


class StorageBackend(ABC):
    """Abstract base class for storage backends."""

    def __init__(self, config: StorageConfig):
        self.config = config

    @abstractmethod
    def search_dense(self, query_vector: list[float], top_k: int) -> list[Document]:
        """Search using dense vectors."""
        pass

    @abstractmethod
    def search_sparse(self, indices: list[int], values: list[float], top_k: int) -> list[Document]:
        """Search using sparse vectors."""
        pass

    @abstractmethod
    def search_hybrid(
        self,
        query_dense: list[float],
        query_sparse_indices: list[int],
        query_sparse_values: list[float],
        top_k: int,
        dense_name: str,
        sparse_name: str,
        rrf_k: int,
    ) -> list[Document]:
        """Hybrid search combining dense and sparse."""
        pass

    @abstractmethod
    def upsert(
        self,
        collection_name: str,
        points: list[dict],
    ) -> None:
        """Upsert points to collection."""
        pass

    @abstractmethod
    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        dense_vector_name: str = "dense",
        sparse_vector_name: str | None = None,
    ) -> None:
        """Create a collection with vector configs."""
        pass

    @abstractmethod
    def has_sparse_vectors(self, collection_name: str) -> bool:
        """Check if collection has sparse vectors."""
        pass

    @abstractmethod
    def get_client(self) -> Any:
        """Get the underlying client for direct access."""
        pass


class QdrantStorageBackend(StorageBackend):
    """Qdrant storage backend implementation."""

    def __init__(self, config: StorageConfig):
        super().__init__(config)
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self.config.url)
        return self._client

    def get_client(self) -> Any:
        return self.client

    def search_dense(self, query_vector: list[float], top_k: int) -> list[Document]:
        results = self.client.query_points(
            collection_name=self.config.collection,
            query=query_vector,
            using="dense",
            limit=top_k,
            score_threshold=self.config.score_threshold if self.config.score_threshold > 0 else None,
        ).points
        return self._points_to_documents(results)

    def search_sparse(self, indices: list[int], values: list[float], top_k: int) -> list[Document]:
        results = self.client.query_points(
            collection_name=self.config.collection,
            query=SparseVector(indices=indices, values=values),
            using="sparse",
            limit=top_k,
            score_threshold=self.config.score_threshold if self.config.score_threshold > 0 else None,
        ).points
        return self._points_to_documents(results)

    def search_hybrid(
        self,
        query_dense: list[float],
        query_sparse_indices: list[int],
        query_sparse_values: list[float],
        top_k: int,
        dense_name: str,
        sparse_name: str,
        rrf_k: int,
    ) -> list[Document]:
        results = self.client.query_points(
            collection_name=self.config.collection,
            prefetch=[
                Prefetch(
                    query=query_dense,
                    using=dense_name,
                    limit=top_k,
                ),
                Prefetch(
                    query=SparseVector(
                        indices=query_sparse_indices,
                        values=query_sparse_values,
                    ),
                    using=sparse_name,
                    limit=top_k,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
            score_threshold=self.config.score_threshold if self.config.score_threshold > 0 else None,
        ).points
        return self._points_to_documents(results)

    def upsert(
        self,
        collection_name: str,
        points: list[dict],
    ) -> None:
        self.client.upsert(collection_name=collection_name, points=points)

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        dense_vector_name: str = "dense",
        sparse_vector_name: str | None = None,
    ) -> None:
        collections = self.client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            logger.info(f"Collection '{collection_name}' already exists. Deleting...")
            self.client.delete_collection(collection_name=collection_name)

        vectors_config = {
            dense_vector_name: VectorParams(size=vector_size, distance=Distance.COSINE),
        }
        sparse_vectors_config = None
        if sparse_vector_name:
            sparse_vectors_config = {
                sparse_vector_name: SparseVectorParams(modifier=Modifier.IDF),
            }

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )
        logger.info(f"Created collection: {collection_name}" + (f" with vectors: {dense_vector_name}" + (f", {sparse_vector_name}" if sparse_vector_name else "")))

    def has_sparse_vectors(self, collection_name: str) -> bool:
        info = self.client.get_collection(collection_name)
        sparse_config = info.config.params.sparse_vectors
        logger.info(f"Collection '{collection_name}' sparse config: {sparse_config}")
        result = sparse_config is not None and len(sparse_config) > 0
        logger.info(f"Has sparse vectors result: {result}")
        return result

    def _points_to_documents(self, results) -> list[Document]:
        documents = []
        seen_ids = set()
        duplicate_count = 0

        for result in results:
            if result.id in seen_ids:
                duplicate_count += 1
                continue
            seen_ids.add(result.id)

            documents.append(
                Document(
                    page_content=result.payload.get("text", ""),
                    metadata={
                        "id": result.id,
                        "score": result.score,
                        **result.payload,
                    },
                )
            )

        if duplicate_count > 0:
            logger.warning(f"Removed {duplicate_count} duplicate results by point ID")

        return documents


def create_storage_backend(config: StorageConfig) -> StorageBackend:
    """Factory function to create a storage backend based on provider."""
    provider = config.provider.lower()
    if provider == "qdrant":
        return QdrantStorageBackend(config)
    raise ValueError(f"Unknown storage provider: {provider}")


def get_default_storage() -> StorageBackend:
    """Get default storage backend from config."""
    from app.config import get_config
    config = get_config()
    storage_config = StorageConfig(
        provider="qdrant",
        url=config.qdrant.url,
        collection=config.qdrant.collection,
        vector_size=config.qdrant.vector_size,
        top_k=config.qdrant.top_k,
        score_threshold=config.qdrant.score_threshold,
    )
    return create_storage_backend(storage_config)