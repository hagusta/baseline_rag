from app.config import get_config
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        config = get_config()
        self.model_name = model_name or config.embedding.model
        self.device = device or config.embedding.device
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.normalize = config.embedding.normalize_embeddings

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, normalize_embeddings=self.normalize)
        return embeddings.tolist()

    def embed_single(self, text: str) -> list[float]:
        return self.embed([text])[0]


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder