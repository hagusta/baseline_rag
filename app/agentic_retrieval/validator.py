from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.agentic_retrieval.models import AgentMemory, ValidationResult
from app.agentic_retrieval.prompts import VALIDATE_PROMPT


class Validator:
    def __init__(self, llm: BaseChatModel):
        self.llm = llm.with_structured_output(ValidationResult)

    def validate(self, memory: AgentMemory, contexts: list[Document]) -> list[Document]:
        validated = []
        for ctx in contexts:
            result = self.llm.invoke(
                VALIDATE_PROMPT.format(
                    human_prompt=memory.human_prompt,
                    knowledge_graph=memory.knowledge_graph.to_prompt_str(),
                    context=ctx.page_content,
                )
            )
            if result.is_relevant:
                validated.append(ctx)
        return validated
