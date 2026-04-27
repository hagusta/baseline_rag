from app.config import get_config
from app.llm_tracker import LLMTracker
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI


class LLM:
    def __init__(
        self,
        server: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ):
        config = get_config()
        self.server = server or config.llm.server
        self.model = model or config.llm.model
        self.api_key = api_key or config.llm.api_key
        self.temperature = config.llm.temperature
        self.max_tokens = config.llm.max_tokens

        self.client = ChatOpenAI(
            base_url=self.server,
            model=self.model,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            request_timeout=60,
        )

        self.tracker = LLMTracker(config.llm.price_per_token)

    def chat(self, messages: list[dict[str, str]]) -> str:
        langchain_messages = [
            HumanMessage(content=msg["content"]) for msg in messages
        ]
        response = self.client.invoke(langchain_messages)

        usage = response.response_metadata.get("usage", {})
        if usage:
            self.tracker.add_usage(
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0)
            )

        return response.content

    def complete(self, prompt: str) -> str:
        return self.chat([{"content": prompt}])

    def log_usage(self):
        self.tracker.log_summary()


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm