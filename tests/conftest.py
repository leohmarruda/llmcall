"""Shared fixtures for llmcall tests."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

MODEL = "openai/gpt-4o-mini"


@pytest.fixture(autouse=True)
def skip_model_provider_lookup(request, mocker):
    """Avoid LiteLLM provider resolution noise in tests that use a valid model."""
    if request.node.name == "test_unknown_model_string_raises_valueerror":
        yield
        return
    mocker.patch("llmcall.call._ensure_model_recognized")
    yield


@pytest.fixture
def mock_completion(mocker):
    """Patch litellm.completion and return the mock for assertions."""
    response = make_completion_response("assistant reply", cost=0.002)
    mock = mocker.patch("llmcall.call.litellm.completion", return_value=response)
    return mock


@pytest.fixture
def mock_acompletion(mocker):
    response = make_completion_response("async reply", cost=0.002)

    async def _acompletion(**kwargs):
        return response

    mock = mocker.patch("llmcall.call.litellm.acompletion", side_effect=_acompletion)
    mock._response = response
    return mock


def make_completion_response(content: str, *, prompt_tokens: int = 10, completion_tokens: int = 5, cost: float = 0.01):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    response = SimpleNamespace(usage=usage, choices=[choice])
    response.model_dump = lambda: {"content": content}
    response._test_cost = cost
    return response


def sample_response(**overrides) -> "LLMResponse":
    from llmcall.models import LLMResponse

    defaults = dict(
        content="# Title\n\nBody text.",
        model=MODEL,
        provider="openai",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        estimated_cost_usd=0.002,
        latency_seconds=0.5,
        request_id="req-1",
    )
    defaults.update(overrides)
    return LLMResponse(**defaults)
