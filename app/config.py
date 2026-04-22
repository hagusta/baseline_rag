import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class LLMConfig(BaseModel):
    server: str = "https://openrouter.ai/api/v1"
    model: str = "openrouter/free"
    api_key: str = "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"
    temperature: float = 0.1
    max_tokens: int = 512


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


class DataConfig(BaseModel):
    source_json: str = "data/staging/json/data.json"
    processed_dir: str = "data/processed"


class EvalConfig(BaseModel):
    questions_file: str = "data/eval/json/ComplexWebQuestions_dev.json"
    snippets_file: str = "data/staging/json/data.json"


class Config(BaseModel):
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    qdrant: QdrantConfig = QdrantConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    data: DataConfig = DataConfig()
    eval: EvalConfig = EvalConfig()

    @classmethod
    def load(cls, config_path: str = "config.yaml") -> "Config":
        path = Path(config_path)
        if not path.exists():
            return cls()

        with open(path) as f:
            data = yaml.safe_load(f)

        return cls(**data)


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config.load()
    return _config
