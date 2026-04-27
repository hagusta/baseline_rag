import re
import mmh3
import numpy as np
from typing import List
from qdrant_client.models import SparseVector


def tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def compute_token_id(token: str) -> int:
    return abs(mmh3.hash(token))


class BM25Encoder:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_token_ids: List[np.ndarray] = []
        self.avg_doc_len = 0.0

    def fit(self, texts: List[str]):
        self.corpus_token_ids = []
        total_len = 0
        for text in texts:
            tokens = tokenize(text)
            token_ids = np.array([compute_token_id(t) for t in tokens], dtype=np.uint32)
            self.corpus_token_ids.append(token_ids)
            total_len += len(tokens)
        self.avg_doc_len = total_len / len(texts) if texts else 1.0

    def embed_query(self, query: str) -> SparseVector:
        tokens = tokenize(query)
        token_ids = sorted(set(compute_token_id(t) for t in tokens))
        return SparseVector(
            indices=token_ids,
            values=[1.0] * len(token_ids)
        )


_encoder: BM25Encoder | None = None


def get_encoder() -> BM25Encoder:
    global _encoder
    if _encoder is None:
        _encoder = BM25Encoder()
    return _encoder