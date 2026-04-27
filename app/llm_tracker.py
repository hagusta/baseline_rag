from dataclasses import dataclass
from logging import getLogger

logger = getLogger(__name__)


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    request_count: int = 0


class LLMTracker:
    def __init__(self, price_per_token: float = 0.0):
        self.usage = LLMUsage()
        self.price_per_token = price_per_token

    def add_usage(self, input_tokens: int, output_tokens: int):
        tokens = input_tokens + output_tokens
        cost = tokens * self.price_per_token

        self.usage.input_tokens += input_tokens
        self.usage.output_tokens += output_tokens
        self.usage.total_tokens += tokens
        self.usage.total_cost += cost
        self.usage.request_count += 1

        logger.info(f"LLM: {input_tokens} in / {output_tokens} out = {tokens} tokens, ${cost:.6f}")

    def log_summary(self):
        u = self.usage
        logger.info(f"LLM Summary: {u.request_count} requests, {u.total_tokens} tokens, ${u.total_cost:.4f}")