"""LiteLLM dispatch, retry, and response mapping."""
from __future__ import annotations

import time
from typing import Callable, Union

import litellm
from litellm import completion_cost, token_counter

from .models import CallConstraints, LLMError, LLMResponse
from ._providers import extract_provider


def check_budget(
    model: str,
    messages: list[dict],
    constraints: CallConstraints,
    request_id: str,
) -> LLMError | None:
    if constraints.max_cost_usd is None:
        return None
    try:
        input_tokens = token_counter(model=model, messages=messages)
        output_tokens = constraints.max_tokens or 1000
        cost = completion_cost(
            model=model,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
        )
        if cost > constraints.max_cost_usd:
            return LLMError(
                error_type="budget_exceeded",
                message=(
                    f"Estimated cost ${cost:.6f} exceeds "
                    f"max_cost_usd=${constraints.max_cost_usd}."
                ),
                provider=extract_provider(model),
                model=model,
                request_id=request_id,
                retries_attempted=0,
            )
    except Exception:
        pass
    return None


def dry_run_response(model: str, messages: list[dict], request_id: str) -> LLMResponse:
    try:
        input_tokens = token_counter(model=model, messages=messages)
    except Exception:
        input_tokens = 0
    try:
        cost = completion_cost(model=model, prompt_tokens=input_tokens, completion_tokens=0)
    except Exception:
        cost = 0.0
    return LLMResponse(
        content="",
        model=model,
        provider=extract_provider(model),
        input_tokens=input_tokens,
        output_tokens=0,
        total_tokens=input_tokens,
        estimated_cost_usd=cost,
        latency_seconds=0.0,
        request_id=request_id,
        is_dry_run=True,
    )


def completion_kwargs(model: str, messages: list[dict], constraints: CallConstraints) -> dict:
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "timeout": constraints.timeout_seconds,
        "num_retries": 0,
    }
    if constraints.max_tokens:
        kwargs["max_tokens"] = constraints.max_tokens
    if constraints.temperature is not None:
        kwargs["temperature"] = constraints.temperature
    if constraints.response_format == "json":
        kwargs["response_format"] = {"type": "json_object"}
    if constraints.reasoning_effort is not None:
        kwargs["reasoning_effort"] = constraints.reasoning_effort
    if constraints.extra_params:
        kwargs.update(constraints.extra_params)
    return kwargs


def message_content(message) -> str:
    content = message.content or ""
    if content.strip():
        return content
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning:
        return reasoning
    fields = getattr(message, "provider_specific_fields", None)
    if isinstance(fields, dict):
        return fields.get("reasoning_content") or fields.get("reasoning") or ""
    return ""


def response_from_completion(response, model: str, request_id: str, t0: float) -> LLMResponse:
    latency = time.perf_counter() - t0
    usage = response.usage or {}
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    try:
        cost = completion_cost(completion_response=response)
    except Exception:
        cost = 0.0
    return LLMResponse(
        content=message_content(response.choices[0].message),
        model=model,
        provider=extract_provider(model),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        estimated_cost_usd=cost,
        latency_seconds=latency,
        request_id=request_id,
        raw=response.model_dump() if hasattr(response, "model_dump") else {},
    )


def map_litellm_exception(
    exc: Exception,
    model: str,
    request_id: str,
    retries: int,
) -> LLMError:
    provider = extract_provider(model)
    raw = {"exception_type": type(exc).__name__, "message": str(exc)}
    exc_name = type(exc).__name__
    msg = str(exc)

    if "AuthenticationError" in exc_name or "401" in msg or "403" in msg:
        return LLMError(
            error_type="auth", message=msg, provider=provider, model=model,
            request_id=request_id, retries_attempted=0, raw=raw,
        )
    if "RateLimitError" in exc_name or "429" in msg:
        return LLMError(
            error_type="rate_limit", message=msg, provider=provider, model=model,
            request_id=request_id, retries_attempted=retries, raw=raw,
        )
    if "Timeout" in exc_name or "timeout" in msg.lower():
        return LLMError(
            error_type="timeout", message=msg, provider=provider, model=model,
            request_id=request_id, retries_attempted=retries, raw=raw,
        )
    return LLMError(
        error_type="provider_error", message=msg, provider=provider, model=model,
        request_id=request_id, retries_attempted=retries, raw=raw,
    )


def _retry_decorator(constraints: CallConstraints):
    import tenacity

    return tenacity.retry(
        stop=tenacity.stop_after_attempt(constraints.retries + 1),
        wait=tenacity.wait_exponential(
            multiplier=constraints.retry_backoff_base, min=0.5, max=60
        ) + tenacity.wait_random(0, 1),
        retry=tenacity.retry_if_exception_type((
            litellm.exceptions.RateLimitError,
            litellm.exceptions.ServiceUnavailableError,
            litellm.exceptions.APIConnectionError,
        )),
        reraise=True,
    )


async def execute_async(
    invoke: Callable[[], object],
    model: str,
    request_id: str,
    constraints: CallConstraints,
) -> Union[LLMResponse, LLMError]:
    @_retry_decorator(constraints)
    async def _do_call():
        return await invoke()

    t0 = time.perf_counter()
    try:
        response = await _do_call()
    except litellm.exceptions.AuthenticationError as exc:
        return map_litellm_exception(exc, model, request_id, 0)
    except litellm.exceptions.RateLimitError as exc:
        return map_litellm_exception(exc, model, request_id, constraints.retries)
    except litellm.exceptions.Timeout as exc:
        return map_litellm_exception(exc, model, request_id, 0)
    except Exception as exc:
        return map_litellm_exception(exc, model, request_id, constraints.retries)
    return response_from_completion(response, model, request_id, t0)


def execute_sync(
    invoke: Callable[[], object],
    model: str,
    request_id: str,
    constraints: CallConstraints,
) -> Union[LLMResponse, LLMError]:
    @_retry_decorator(constraints)
    def _do_call():
        return invoke()

    t0 = time.perf_counter()
    try:
        response = _do_call()
    except litellm.exceptions.AuthenticationError as exc:
        return map_litellm_exception(exc, model, request_id, 0)
    except litellm.exceptions.RateLimitError as exc:
        return map_litellm_exception(exc, model, request_id, constraints.retries)
    except litellm.exceptions.Timeout as exc:
        return map_litellm_exception(exc, model, request_id, 0)
    except Exception as exc:
        return map_litellm_exception(exc, model, request_id, constraints.retries)
    return response_from_completion(response, model, request_id, t0)
