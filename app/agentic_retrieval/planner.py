from langchain_core.language_models import BaseChatModel

from app.agentic_retrieval.models import AgentMemory, QueryPlan
from app.agentic_retrieval.prompts import INITIAL_PLAN_PROMPT, ITERATIVE_PLAN_PROMPT


class Planner:
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.initial_plan_chain = llm.with_structured_output(QueryPlan)
        self.iterative_plan_chain = llm.with_structured_output(QueryPlan)

    def plan(self, memory: AgentMemory, iteration: int) -> QueryPlan:
        if iteration == 0:
            return self._initial_plan(memory)
        return self._iterative_plan(memory)

    def _initial_plan(self, memory: AgentMemory) -> QueryPlan:
        prompt = INITIAL_PLAN_PROMPT.format(human_prompt=memory.human_prompt)
        return self.initial_plan_chain.invoke(prompt)

    def _iterative_plan(self, memory: AgentMemory) -> QueryPlan:
        contexts_summary = self._build_contexts_summary(memory)
        prompt = ITERATIVE_PLAN_PROMPT.format(
            human_prompt=memory.human_prompt,
            knowledge_graph=memory.knowledge_graph.to_prompt_str(),
            contexts_summary=contexts_summary,
        )
        return self.iterative_plan_chain.invoke(prompt)

    def _build_contexts_summary(self, memory: AgentMemory, max_length: int = 200) -> str:
        if not memory.retrieved_contexts:
            return "(no contexts retrieved yet)"
        summaries = []
        for i, ctx in enumerate(memory.retrieved_contexts, 1):
            content = ctx.get("content", "")
            summary = content[:max_length] + "..." if len(content) > max_length else content
            summaries.append(f"[{i}] {summary}")
        return "\n\n".join(summaries)
