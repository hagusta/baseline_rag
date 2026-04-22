from typing import Any

from app.config import get_config
from app.embedding import get_embedder
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, MatchText


class Retriever:
    def __init__(self, qdrant_url: str | None = None, collection: str | None = None):
        config = get_config()
        self.qdrant = QdrantClient(url=qdrant_url or config.qdrant.url)
        self.collection = collection or config.qdrant.collection
        self.top_k = config.qdrant.top_k
        self.score_threshold = config.qdrant.score_threshold

    def search(self, query: str, top_k: int | None = None) -> list[Document]:
        embedder = get_embedder()
        query_vector = embedder.embed_single(query)

        results = self.qdrant.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k or self.top_k,
            score_threshold=self.score_threshold if self.score_threshold > 0 else None,
        ).points

        documents = []
        for result in results:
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

        return documents


_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever
