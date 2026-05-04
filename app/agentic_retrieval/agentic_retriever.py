from app.config import get_config
from app.agentic_retrieval.models import AgentMemory
from app.agentic_retrieval.planner import Planner
from app.agentic_retrieval.validator import Validator


class AgenticRetriever:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self.planner = Planner(llm)
        self.validator = Validator(llm)

    def retrieve(self, query: str) -> list:
        config = get_config()
        max_iterations = config.agentic_retrieval.max_iterations
        top_k = config.agentic_retrieval.top_k

        memory = AgentMemory(human_prompt=query)

        for i in range(max_iterations):
            plan = self.planner.plan(memory, i)

            contexts = self.retriever.search(
                plan.query_string, top_k=top_k, rerank=False
            )

            validated = self.validator.validate(memory, contexts)

            for ctx in validated:
                memory.add_context(
                    content=ctx.page_content,
                    metadata=ctx.metadata,
                    relevance_score=0.0,
                )

            memory.update_knowledge_graph(plan)
            memory.query_history.append(plan.query_string)

            if plan.knowledge_gap is None:
                break

        return self._to_documents(memory)

    def _to_documents(self, memory: AgentMemory) -> list:
        from langchain_core.documents import Document

        docs = []
        for ctx in memory.retrieved_contexts:
            docs.append(
                Document(
                    page_content=ctx["content"],
                    metadata=ctx["metadata"],
                )
            )
        return docs
