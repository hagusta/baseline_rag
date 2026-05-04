from enum import Enum
from pydantic import BaseModel, Field


class EntityType(str, Enum):
    PERSON = "person"
    EVENT = "event"
    LOCATION = "location"
    ORGANIZATION = "organization"
    CONCEPT = "concept"


class Entity(BaseModel):
    name: str
    type: EntityType
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class KnowledgeGraph(BaseModel):
    nodes: dict[str, Entity] = Field(default_factory=dict)
    edges: list[tuple[str, str, str]] = Field(default_factory=list)

    def add_entity(self, entity: Entity):
        if entity.name not in self.nodes:
            self.nodes[entity.name] = entity

    def add_edge(self, source: str, target: str, relation: str):
        edge = (source, target, relation)
        if edge not in self.edges:
            self.edges.append(edge)

    def to_prompt_str(self) -> str:
        if not self.nodes and not self.edges:
            return "(empty)"
        parts = []
        if self.nodes:
            nodes_str = ", ".join(f"{e.name} ({e.type.value})" for e in self.nodes.values())
            parts.append(f"Entities: {nodes_str}")
        if self.edges:
            edges_str = ", ".join(f"{s} --{r}--> {t}" for s, t, r in self.edges)
            parts.append(f"Relations: {edges_str}")
        return " | ".join(parts)


class QueryPlan(BaseModel):
    query_string: str
    entities: list[Entity]
    knowledge_gap: str | None = Field(default=None, description="None if satisfied")
    confidence: float = Field(ge=0.0, le=1.0)


class ValidationResult(BaseModel):
    is_relevant: bool
    reason: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class AgentMemory(BaseModel):
    human_prompt: str
    retrieved_contexts: list[dict] = Field(default_factory=list)
    knowledge_graph: KnowledgeGraph = Field(default_factory=KnowledgeGraph)
    iteration_count: int = 0
    query_history: list[str] = Field(default_factory=list)

    def add_context(self, content: str, metadata: dict, relevance_score: float):
        self.retrieved_contexts.append({
            "content": content,
            "metadata": metadata,
            "relevance_score": relevance_score,
        })

    def update_knowledge_graph(self, plan: QueryPlan):
        for entity in plan.entities:
            self.knowledge_graph.add_entity(entity)
        self.iteration_count += 1
