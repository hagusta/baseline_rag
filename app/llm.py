import time
from app.config import get_config
from app.llm_tracker import LLMTracker
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI


class RateLimitedChatOpenAI(ChatOpenAI):
    """ChatOpenAI with rate limiting (< 40 calls/minute)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_call_time = 0
        self._min_interval = 60 / 40  # 1.5s between calls

    def invoke(self, *args, **kwargs):
        now = time.monotonic()
        elapsed = now - self._last_call_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call_time = time.monotonic()
        return super().invoke(*args, **kwargs)


class TrackingRateLimitedChatOpenAI(RateLimitedChatOpenAI):
    """Rate-limited ChatOpenAI that reports usage to LLMTracker."""

    def __init__(self, tracker=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tracker = tracker

    def _extract_usage(self, response):
        """Extract token usage from response, checking all possible locations."""
        prompt_tokens = 0
        completion_tokens = 0

        # Check response_metadata (older LangChain / OpenAI direct)
        if hasattr(response, 'response_metadata'):
            usage = response.response_metadata.get("usage", {})
            if usage:
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)

        # Check usage_metadata (newer LangChain)
        if prompt_tokens == 0 and hasattr(response, 'usage_metadata'):
            prompt_tokens = response.usage_metadata.get("input_tokens", 0)
            completion_tokens = response.usage_metadata.get("output_tokens", 0)

        return prompt_tokens, completion_tokens

    def invoke(self, *args, **kwargs):
        response = super().invoke(*args, **kwargs)
        prompt_tokens, completion_tokens = self._extract_usage(response)
        if (prompt_tokens > 0 or completion_tokens > 0) and self._tracker:
            self._tracker.add_usage(prompt_tokens, completion_tokens)
        return response

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        response = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        # Extract usage from the AIMessage in the generation
        if response.generations:
            for gen in response.generations:
                if hasattr(gen, 'message'):
                    prompt_tokens, completion_tokens = self._extract_usage(gen.message)
                    if (prompt_tokens > 0 or completion_tokens > 0) and self._tracker:
                        self._tracker.add_usage(prompt_tokens, completion_tokens)
        return response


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

        self.tracker = LLMTracker(config.llm.price_per_token)

        self.client = TrackingRateLimitedChatOpenAI(
            tracker=self.tracker,
            base_url=self.server,
            model=self.model,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            request_timeout=60,
        )

    def chat(self, messages: list[dict[str, str]]) -> str:
        langchain_messages = [
            HumanMessage(content=msg["content"]) for msg in messages
        ]
        response = self.client.invoke(langchain_messages)

        return response.content

    def complete(self, prompt: str) -> str:
        return self.chat([{"content": prompt}])

    def get_langchain_llm(self):
        return self.client

    def log_usage(self):
        self.tracker.log_summary()


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm