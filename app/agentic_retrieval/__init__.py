from app.agentic_retrieval.agentic_retriever import AgenticRetriever
from app.agentic_retrieval.models import (
    AgentMemory,
    Entity,
    EntityType,
    KnowledgeGraph,
    QueryPlan,
    ValidationResult,
)

__all__ = [
    "AgenticRetriever",
    "AgentMemory",
    "Entity",
    "EntityType",
    "KnowledgeGraph",
    "QueryPlan",
    "ValidationResult",
    "get_agentic_retriever",
]

_agentic_retriever = None


def get_agentic_retriever(retriever=None, llm=None):
    global _agentic_retriever
    if _agentic_retriever is None:
        if retriever is None or llm is None:
            from app.retriever import get_retriever
            from app.llm import LLM

            config = __import__("app.config", fromlist=["get_config"]).get_config()
            retriever = retriever or get_retriever()
            llm = LLM(
                server=config.agentic_retrieval.llm.server,
                model=config.agentic_retrieval.llm.model,
                api_key=config.agentic_retrieval.llm.api_key,
            )
        _agentic_retriever = AgenticRetriever(retriever, llm)
    return _agentic_retriever
