import logging
from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        logger.info(f"Reranker initialized with model: {model_name}")

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            logger.info(f"Loading reranker model: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return documents

        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.model.predict(pairs)

        scored = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

        # Deduplicate by metadata ID
        seen_ids = set()
        reranked = []
        for doc, score in scored:
            doc_id = doc.metadata.get('id', '')
            if doc_id and doc_id in seen_ids:
                continue
            if doc_id:
                seen_ids.add(doc_id)
            reranked.append(doc)

        if len(reranked) < len(documents):
            logger.info(f"Reranker dedup: {len(documents)} -> {len(reranked)}")

        logger.info(f"Reranked {len(reranked)} documents")
        return reranked


_reranker: Reranker | None = None


def get_reranker(model_name: str | None = None) -> Reranker:
    global _reranker
    if _reranker is None:
        from app.config import get_config
        config = get_config()
        model = model_name or config.reranker.model
        _reranker = Reranker(model)
    return _reranker