import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class LoggingFileConfig(BaseModel):
    enabled: bool = True
    path: str = "logs/app.log"
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5


class LoggingConfig(BaseModel):
    level: str = "DEBUG"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: LoggingFileConfig = LoggingFileConfig()


class LLMConfig(BaseModel):
    server: str = "https://openrouter.ai/api/v1"
    model: str = "openrouter/free"
    api_key: str = os.getenv("LLM_API_KEY", "")
    temperature: float = 0.1
    max_tokens: int = 512
    price_per_token: float = 0.0


class EmbeddingsConfig(BaseModel):
    model: str = "text-embedding-ada-002"
    api_key: str = os.getenv("LLM_API_KEY", "")


class EmbeddingConfig(BaseModel):
    model: str = "all-MiniLM-L6-v2"
    device: str = "cpu"
    normalize_embeddings: bool = True


class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    collection: str = "baseline_rag"
    vector_size: int = 384
    top_k: int = 5
    score_threshold: float = 0.0


class ChunkingConfig(BaseModel):
    max_chars: int = 300
    overlap: int = 0
    preserve_sentence: bool = True
    batch_size: int = 500
    progress_every_n_batches: int = 10


class DataConfig(BaseModel):
    source_json: str = "data/staging/json/data.json"
    processed_dir: str = "data/processed"


class EvalConfig(BaseModel):
    questions_file: str = "data/eval/json/ComplexWebQuestions_dev.json"
    snippets_file: str = "data/staging/json/data.json"


class StorageBackendConfig(BaseModel):
    provider: str = "qdrant"
    url: str = "http://localhost:6333"
    collection: str = "baseline_rag"


class DenseStorageConfig(StorageBackendConfig):
    vector_size: int = 384
    dense_vector_name: str = "dense"


class SparseStorageConfig(StorageBackendConfig):
    sparse_vector_name: str = "sparse"


class StorageConfig(BaseModel):
    dense: DenseStorageConfig = DenseStorageConfig()
    sparse: SparseStorageConfig = SparseStorageConfig()


class RetrievalConfig(BaseModel):
    k_values: list[int] = [3]
    source_json: str = "data/staging/json/data.json"
    log_file: str = "logs/retrieval_metrics.log"
    track_details: bool = True
    details_file: str = "logs/retrieval_details.json"


class EvalRandomConfig(BaseModel):
    n_questions: int = 10
    m_questions: int = 100
    seed: int = 42
    cache_dir: str = "eval/run"


class HybridSearchConfig(BaseModel):
    enabled: bool = False
    sparse_vector_name: str = "sparse"
    dense_vector_name: str = "dense"
    fusion_rrf_k: int = 60
    bm25_k: float = 1.5
    bm25_b: float = 0.75


class RerankerConfig(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    initial_k: int = 10


class AgenticRetrievalLLMConfig(BaseModel):
    server: str = "https://api.cerebras.ai/v1"
    model: str = "llama3.1-8b"
    api_key: str = os.getenv("LLM_API_KEY", "")
    temperature: float = 0.0
    max_tokens: int = 1024
    price_per_token: float = 0.0


class AgenticRetrievalConfig(BaseModel):
    enabled: bool = False
    max_iterations: int = 3
    top_k: int = 5
    entity_extractor: str = "llm"
    llm: AgenticRetrievalLLMConfig = AgenticRetrievalLLMConfig()


class Config(BaseModel):
    logging: LoggingConfig = LoggingConfig()
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    qdrant: QdrantConfig = QdrantConfig()
    storage: StorageConfig = StorageConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    data: DataConfig = DataConfig()
    eval: EvalConfig = EvalConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    eval_random: EvalRandomConfig = EvalRandomConfig()
    hybrid_search: HybridSearchConfig = HybridSearchConfig()
    reranker: RerankerConfig = RerankerConfig()
    agentic_retrieval: AgenticRetrievalConfig = AgenticRetrievalConfig()

    @classmethod
    def load(cls, config_path: str | None = None) -> "Config":
        if config_path is None:
            project_root = Path(__file__).parent.parent
            config_path = str(project_root / "config.yaml")

        path = Path(config_path)
        if not path.exists():
            config = cls()
        else:
            with open(path) as f:
                data = yaml.safe_load(f)
            config = cls(**data)

        if not config.llm.api_key:
            env_key = os.getenv("LLM_API_KEY", "")
            if env_key:
                config.llm.api_key = env_key

        return config


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config.load()
    return _config
