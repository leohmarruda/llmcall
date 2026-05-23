"""Token and cost helpers matching the public API spec."""
from __future__ import annotations

from litellm import completion_cost, token_counter


def count_tokens(model: str, text: str) -> int:
    return token_counter(model=model, text=text)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    return completion_cost(
        model=model,
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
    )
