"""Tests for llmcall.call / acall — nano-spec §2.2 edge cases."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import litellm
import pytest

from llmcall import acall, call, count_tokens, estimate_cost
from llmcall.models import CallConstraints, InputPart, LLMError, LLMResponse, Message
from tests.conftest import MODEL, make_completion_response


# ── dry_run ──────────────────────────────────────────────────────────────────

def test_dry_run_returns_llmresponse_no_api_call(mocker):
    completion = mocker.patch("llmcall.call.litellm.completion")
    result = call(MODEL, "hello world", dry_run=True)
    completion.assert_not_called()
    assert isinstance(result, LLMResponse)
    assert result.is_dry_run is True
    assert result.latency_seconds == 0.0


def test_dry_run_content_is_empty_string():
    result = call(MODEL, "hello world", dry_run=True)
    assert result.content == ""


def test_dry_run_estimates_tokens_without_calling_provider(mocker):
    mocker.patch("llmcall._completion.token_counter", return_value=42)
    result = call(MODEL, "hello world", dry_run=True)
    assert result.input_tokens == 42


# ── budget guard ─────────────────────────────────────────────────────────────

def test_budget_exceeded_returns_error_before_call(mocker):
    mocker.patch("llmcall._completion.token_counter", return_value=100)
    mocker.patch("llmcall._completion.completion_cost", return_value=1.0)
    completion = mocker.patch("llmcall.call.litellm.completion")
    result = call(
        MODEL,
        "hello",
        constraints=CallConstraints(max_cost_usd=0.001),
    )
    completion.assert_not_called()
    assert isinstance(result, LLMError)
    assert result.error_type == "budget_exceeded"


def test_budget_not_exceeded_allows_call(mock_completion):
    result = call(
        MODEL,
        "hello",
        constraints=CallConstraints(max_cost_usd=10.0),
    )
    mock_completion.assert_called_once()
    assert isinstance(result, LLMResponse)


# ── retry and rate limit ─────────────────────────────────────────────────────

def test_rate_limit_retries_up_to_max_then_returns_error(mocker):
    err = litellm.exceptions.RateLimitError("429", "openai", "gpt-4o-mini")
    completion = mocker.patch("llmcall.call.litellm.completion", side_effect=err)
    result = call(MODEL, "hi", constraints=CallConstraints(retries=2, retry_backoff_base=0.01))
    assert isinstance(result, LLMError)
    assert result.error_type == "rate_limit"
    assert completion.call_count == 3


def test_rate_limit_uses_exponential_backoff(mocker):
    err = litellm.exceptions.RateLimitError("429", "openai", "gpt-4o-mini")
    mocker.patch("llmcall.call.litellm.completion", side_effect=err)
    sleeps: list[float] = []
    mocker.patch("tenacity.nap.time.sleep", side_effect=lambda s: sleeps.append(s))
    call(MODEL, "hi", constraints=CallConstraints(retries=2, retry_backoff_base=2.0))
    assert len(sleeps) >= 2
    assert sleeps[1] > sleeps[0]


def test_auth_error_does_not_retry(mocker):
    err = litellm.exceptions.AuthenticationError("401", "openai", "gpt-4o-mini")
    completion = mocker.patch("llmcall.call.litellm.completion", side_effect=err)
    result = call(MODEL, "hi", constraints=CallConstraints(retries=3))
    assert isinstance(result, LLMError)
    assert result.error_type == "auth"
    assert result.retries_attempted == 0
    assert completion.call_count == 1


def test_provider_5xx_retries_then_returns_error(mocker):
    err = litellm.exceptions.ServiceUnavailableError("503", "openai", "gpt-4o-mini")
    completion = mocker.patch("llmcall.call.litellm.completion", side_effect=err)
    result = call(MODEL, "hi", constraints=CallConstraints(retries=1, retry_backoff_base=0.01))
    assert isinstance(result, LLMError)
    assert result.error_type == "provider_error"
    assert completion.call_count == 2


# ── timeout ──────────────────────────────────────────────────────────────────

def test_timeout_returns_llmerror(mocker):
    err = litellm.exceptions.Timeout("timed out", "openai", "gpt-4o-mini")
    mocker.patch("llmcall.call.litellm.completion", side_effect=err)
    result = call(MODEL, "hi")
    assert isinstance(result, LLMError)
    assert result.error_type == "timeout"


# ── context window ───────────────────────────────────────────────────────────

def test_context_exceeded_blocks_call(mocker):
    mocker.patch("llmcall._messages.get_context_window", return_value=50)
    mocker.patch("llmcall._messages.token_counter", return_value=100)
    completion = mocker.patch("llmcall.call.litellm.completion")
    result = call(MODEL, "x" * 500)
    completion.assert_not_called()
    assert isinstance(result, LLMError)
    assert result.error_type == "context_exceeded"


# ── input validation ─────────────────────────────────────────────────────────

def test_image_input_on_non_vision_model_returns_error():
    result = call(
        "openai/gpt-3.5-turbo",
        [InputPart(type="image", content="abc", mime_type="image/png")],
    )
    assert isinstance(result, LLMError)
    assert result.error_type == "invalid_input"


def test_file_path_not_found_returns_error():
    result = call(
        MODEL,
        [InputPart(type="file", content="definitely/missing/file.pdf")],
    )
    assert isinstance(result, LLMError)
    assert result.error_type == "invalid_input"


def test_history_missing_file_returns_error():
    history = [
        Message(role="user", content=[InputPart(type="file", content="no/such/file.pdf")]),
    ]
    result = call(MODEL, "follow up", history=history)
    assert isinstance(result, LLMError)
    assert result.error_type == "invalid_input"


def test_unknown_model_string_raises_valueerror():
    with pytest.raises(ValueError):
        call("notamodel/fake-7b", "hello")


# ── json mode ────────────────────────────────────────────────────────────────

def test_json_mode_invalid_json_returns_content_not_error(mocker):
    response = make_completion_response("not valid json {{{")
    mocker.patch("llmcall.call.litellm.completion", return_value=response)
    mocker.patch("llmcall._completion.completion_cost", return_value=0.01)
    result = call(
        MODEL,
        "return json",
        constraints=CallConstraints(response_format="json"),
    )
    assert isinstance(result, LLMResponse)
    assert result.content == "not valid json {{{"


# ── response shape ───────────────────────────────────────────────────────────

def test_successful_response_has_required_fields(mock_completion, mocker):
    mocker.patch("llmcall._completion.completion_cost", return_value=0.05)
    result = call(MODEL, "hi")
    assert isinstance(result, LLMResponse)
    for field in (
        "content", "model", "provider", "input_tokens", "output_tokens",
        "total_tokens", "estimated_cost_usd", "latency_seconds", "request_id",
    ):
        assert getattr(result, field) is not None


def test_request_id_is_unique_per_call(mocker):
    mocker.patch(
        "llmcall.call.litellm.completion",
        return_value=make_completion_response("ok"),
    )
    mocker.patch("llmcall._completion.completion_cost", return_value=0.01)
    r1 = call(MODEL, "a")
    r2 = call(MODEL, "b")
    assert r1.request_id != r2.request_id


def test_estimated_cost_usd_is_positive(mock_completion, mocker):
    mocker.patch("llmcall._completion.completion_cost", return_value=0.05)
    result = call(MODEL, "hi")
    assert result.estimated_cost_usd > 0


def test_reasoning_content_used_when_content_empty(mocker):
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    message = SimpleNamespace(content=None, reasoning_content="ok")
    choice = SimpleNamespace(message=message)
    response = SimpleNamespace(usage=usage, choices=[choice])
    response.model_dump = lambda: {}
    mocker.patch("llmcall.call.litellm.completion", return_value=response)
    mocker.patch("llmcall._completion.completion_cost", return_value=0.01)
    result = call(MODEL, "hi")
    assert isinstance(result, LLMResponse)
    assert result.content == "ok"


def test_openai_gpt4o_mini_supports_vision_input(mocker):
    mocker.patch("llmcall.call.litellm.completion", return_value=make_completion_response("red"))
    mocker.patch("llmcall._completion.completion_cost", return_value=0.01)
    result = call(
        MODEL,
        [InputPart(type="image", content="abc", mime_type="image/png")],
    )
    assert isinstance(result, LLMResponse)


# ── utilities ────────────────────────────────────────────────────────────────

def test_estimate_cost_wrapper(mocker):
    mocker.patch("llmcall._tokens.completion_cost", return_value=0.123)
    assert estimate_cost(MODEL, 100, 50) == 0.123


def test_count_tokens_wrapper(mocker):
    mocker.patch("llmcall._tokens.token_counter", return_value=17)
    assert count_tokens(MODEL, "hello") == 17


# ── async parity ─────────────────────────────────────────────────────────────

def test_acall_retries_on_rate_limit(mocker):
    err = litellm.exceptions.RateLimitError("429", "openai", "gpt-4o-mini")
    acompletion = mocker.patch("llmcall.call.litellm.acompletion", side_effect=err)
    result = asyncio.run(
        acall(MODEL, "hi", constraints=CallConstraints(retries=2, retry_backoff_base=0.01))
    )
    assert isinstance(result, LLMError)
    assert result.error_type == "rate_limit"
    assert acompletion.call_count == 3


def test_acall_success(mock_acompletion, mocker):
    mocker.patch("llmcall._completion.completion_cost", return_value=0.02)
    result = asyncio.run(acall(MODEL, "hi"))
    assert isinstance(result, LLMResponse)
    assert result.content == "async reply"


# ── reasoning / extra params ─────────────────────────────────────────────────

def test_reasoning_effort_and_extra_params_forwarded_to_litellm(mocker):
    completion = mocker.patch(
        "llmcall.call.litellm.completion", return_value=make_completion_response("ok")
    )
    call(
        MODEL,
        "hi",
        constraints=CallConstraints(
            reasoning_effort="minimal", extra_params={"thinking": {"type": "disabled"}}
        ),
    )
    kwargs = completion.call_args.kwargs
    assert kwargs["reasoning_effort"] == "minimal"
    assert kwargs["thinking"] == {"type": "disabled"}


def test_reasoning_options_absent_by_default(mocker):
    completion = mocker.patch(
        "llmcall.call.litellm.completion", return_value=make_completion_response("ok")
    )
    call(MODEL, "hi")
    kwargs = completion.call_args.kwargs
    assert "reasoning_effort" not in kwargs and "thinking" not in kwargs
