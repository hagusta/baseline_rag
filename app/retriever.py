from typing import Any

from app.config import get_config
from app.embedding import get_embedder
from app.reranker import get_reranker
from app.sparse_encoder import get_encoder
from app.storage_backend import StorageBackend, StorageConfig, create_storage_backend
from langchain_core.documents import Document
import logging

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        dense_storage: StorageBackend | None = None,
        sparse_storage: StorageBackend | None = None,
        search_mode: str | None = None,
    ):
        config = get_config()

        if dense_storage is None:
            dense_config = StorageConfig(
                provider=config.storage.dense.provider,
                url=config.storage.dense.url,
                collection=config.storage.dense.collection,
                vector_size=config.storage.dense.vector_size,
            )
            dense_storage = create_storage_backend(dense_config)

        if sparse_storage is None:
            sparse_config = StorageConfig(
                provider=config.storage.sparse.provider,
                url=config.storage.sparse.url,
                collection=config.storage.sparse.collection,
            )
            sparse_storage = create_storage_backend(sparse_config)

        self.dense_storage = dense_storage
        self.sparse_storage = sparse_storage
        self.top_k = config.qdrant.top_k
        self.score_threshold = config.qdrant.score_threshold
        self.hybrid_config = config.hybrid_search if hasattr(config, 'hybrid_search') else None
        self.reranker_config = config.reranker if hasattr(config, 'reranker') else None
        self.search_mode = search_mode
        self._sparse_checked = False
        self._has_sparse = False
        self._reranker = get_reranker()

    def reset_cache(self):
        """Reset cached state (call before each eval run to force re-check)."""
        self._sparse_checked = False
        self._has_sparse = False
        logger.info("Reset retriever cache")

    def _has_sparse_vectors(self) -> bool:
        if self._sparse_checked:
            return self._has_sparse
        self._has_sparse = self.sparse_storage.has_sparse_vectors(self.sparse_storage.config.collection)
        self._sparse_checked = True
        logger.info(f"Collection '{self.sparse_storage.config.collection}' has sparse vectors: {self._has_sparse}")
        return self._has_sparse

    def _resolve_search_mode(self, mode: str | None) -> str:
        if mode:
            return mode
        if self.search_mode:
            return self.search_mode
        return "hybrid" if (self.hybrid_config and self.hybrid_config.enabled) else "dense"

    def search(self, query: str, top_k: int | None = None, mode: str | None = None, rerank: bool = False) -> list[Document]:
        effective_mode = self._resolve_search_mode(mode)

        if rerank:
            initial_k = self.reranker_config.initial_k if self.reranker_config else 10
            docs = self._execute_search(query, initial_k, effective_mode)
            docs = self._reranker.rerank(query, docs)
            final = docs[:top_k or self.top_k]
        else:
            final = self._execute_search(query, top_k or self.top_k, effective_mode)

        # Log duplicate check
        ids = [d.metadata.get('id', '') for d in final]
        unique_ids = set(ids)
        if len(unique_ids) < len(ids):
            logger.warning(f"Search returned {len(ids)} results with {len(ids) - len(unique_ids)} duplicates")

        return final

    def _execute_search(self, query: str, top_k: int, mode: str) -> list[Document]:
        logger.info(f"Search mode: {mode}")
        if mode == "dense":
            return self._dense_search(query, top_k)
        if mode == "hybrid":
            has_sparse = self._has_sparse_vectors()
            logger.info(f"Has sparse vectors: {has_sparse}")
            if not has_sparse:
                raise RuntimeError(
                    f"Hybrid search requested but collection '{self.sparse_storage.config.collection}' "
                    f"has no sparse vectors. Run ingest with hybrid_search.enabled: true"
                )
            return self._hybrid_search(query, top_k)
        raise ValueError(f"Unknown search mode: {mode}")

    def _dense_search(self, query: str, top_k: int) -> list[Document]:
        logger.debug("search _dense_search")
        embedder = get_embedder()
        query_vector = embedder.embed_single(query)
        return self.dense_storage.search_dense(query_vector, top_k)

    def _hybrid_search(self, query: str, top_k: int) -> list[Document]:
        logger.debug("search _hybrid_search")
        embedder = get_embedder()
        query_vector = embedder.embed_single(query)

        sparse_encoder = get_encoder()
        query_sparse = sparse_encoder.embed_query(query)

        dense_name = self.hybrid_config.dense_vector_name
        sparse_name = self.hybrid_config.sparse_vector_name
        rrf_k = self.hybrid_config.fusion_rrf_k

        return self.dense_storage.search_hybrid(
            query_dense=query_vector,
            query_sparse_indices=query_sparse.indices,
            query_sparse_values=query_sparse.values,
            top_k=top_k,
            dense_name=dense_name,
            sparse_name=sparse_name,
            rrf_k=rrf_k,
        )


_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def get_dense_storage() -> StorageBackend:
    return get_retriever().dense_storage


def get_sparse_storage() -> StorageBackend:
    return get_retriever().sparse_storage
