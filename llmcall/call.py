"""
llmcall.call — Core call() and acall() functions.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Union

import litellm
from litellm import token_counter, completion_cost

from .models import (
    CallConstraints, InputPart, Message,
    LLMResponse, LLMError,
)
from ._providers import resolve_model, supports_vision, get_context_window

# ── Input normalisation ──────────────────────────────────────────────────────

def _build_litellm_content(input: str | list[InputPart]) -> str | list[dict]:
    """Convert llmcall input types to LiteLLM message content format."""
    if isinstance(input, str):
        return input

    parts: list[dict] = []
    for part in input:
        if part.type == "text":
            parts.append({"type": "text", "text": part.content})
        elif part.type == "image":
            mime = part.mime_type or "image/jpeg"
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{part.content}"},
            })
        elif part.type == "file":
            fp = Path(part.content)
            if not fp.exists():
                raise FileNotFoundError(part.content)
            data = fp.read_bytes()
            import base64
            encoded = base64.b64encode(data).decode()
            mime = part.mime_type or "application/octet-stream"
            parts.append({
                "type": "image_url",  # LiteLLM uses image_url for docs too
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            })
    return parts


def _build_messages(
    input: str | list[InputPart],
    system: str | None,
    history: list[Message] | None,
) -> list[dict]:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    for msg in (history or []):
        content = _build_litellm_content(msg.content) if isinstance(msg.content, list) else msg.content
        messages.append({"role": msg.role, "content": content})
    messages.append({"role": "user", "content": _build_litellm_content(input)})
    return messages


def _extract_provider(model: str) -> str:
    return model.split("/")[0] if "/" in model else model


def _ensure_model_recognized(model: str) -> None:
    """Raise ValueError if LiteLLM cannot resolve the model string."""
    try:
        litellm.utils.get_llm_provider(model)
    except Exception as exc:
        raise ValueError(
            f"Unrecognized model string: '{model}'. Check LiteLLM model list."
        ) from exc


def _collect_input_parts(
    input: str | list[InputPart],
    history: list[Message] | None,
) -> list[InputPart]:
    parts: list[InputPart] = []
    if isinstance(input, list):
        parts.extend(input)
    for msg in history or []:
        if isinstance(msg.content, list):
            parts.extend(msg.content)
    return parts


def _text_for_context_check(
    input: str | list[InputPart],
    history: list[Message] | None,
) -> str:
    chunks: list[str] = []
    if isinstance(input, str):
        chunks.append(input)
    else:
        chunks.extend(p.content for p in input if p.type == "text")
    for msg in history or []:
        if isinstance(msg.content, str):
            chunks.append(msg.content)
        else:
            chunks.extend(p.content for p in msg.content if p.type == "text")
    return " ".join(chunks)


# ── Pre-call validation ──────────────────────────────────────────────────────

def _validate(
    model: str,
    input: str | list[InputPart],
    constraints: CallConstraints,
    request_id: str,
    history: list[Message] | None = None,
) -> LLMError | None:
    provider = _extract_provider(model)
    parts = _collect_input_parts(input, history)

    if any(p.type in ("image", "file") for p in parts) and not supports_vision(model):
        return LLMError(
            error_type="invalid_input",
            message=f"Model '{model}' does not support image/file inputs.",
            provider=provider, model=model,
            request_id=request_id, retries_attempted=0,
        )

    for part in parts:
        if part.type == "file" and not Path(part.content).exists():
            return LLMError(
                error_type="invalid_input",
                message=f"File not found: {part.content}",
                provider=provider, model=model,
                request_id=request_id, retries_attempted=0,
            )

    ctx = get_context_window(model)
    if ctx:
        text_content = _text_for_context_check(input, history)
        try:
            tokens = token_counter(model=model, text=text_content)
            if tokens > ctx:
                return LLMError(
                    error_type="context_exceeded",
                    message=f"Estimated input tokens ({tokens}) exceeds context window ({ctx}).",
                    provider=provider, model=model,
                    request_id=request_id, retries_attempted=0,
                )
        except Exception:
            pass

    return None


def _check_budget(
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
                    f"Estimated cost ${cost:.6f} exceeds max_cost_usd=${constraints.max_cost_usd}."
                ),
                provider=_extract_provider(model), model=model,
                request_id=request_id, retries_attempted=0,
            )
    except Exception:
        pass  # if cost estimation fails, let the call proceed
    return None


# ── Error mapping ─────────────────────────────────────────────────────────────

def _map_litellm_exception(
    exc: Exception,
    model: str,
    request_id: str,
    retries: int,
) -> LLMError:
    provider = _extract_provider(model)
    raw = {"exception_type": type(exc).__name__, "message": str(exc)}

    exc_name = type(exc).__name__
    msg = str(exc)

    if "AuthenticationError" in exc_name or "401" in msg or "403" in msg:
        return LLMError(error_type="auth", message=msg,
                        provider=provider, model=model,
                        request_id=request_id, retries_attempted=0, raw=raw)
    if "RateLimitError" in exc_name or "429" in msg:
        return LLMError(error_type="rate_limit", message=msg,
                        provider=provider, model=model,
                        request_id=request_id, retries_attempted=retries, raw=raw)
    if "Timeout" in exc_name or "timeout" in msg.lower():
        return LLMError(error_type="timeout", message=msg,
                        provider=provider, model=model,
                        request_id=request_id, retries_attempted=retries, raw=raw)
    return LLMError(error_type="provider_error", message=msg,
                    provider=provider, model=model,
                    request_id=request_id, retries_attempted=retries, raw=raw)


# ── Dry run ───────────────────────────────────────────────────────────────────

def _dry_run_response(model: str, messages: list[dict], request_id: str) -> LLMResponse:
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
        provider=_extract_provider(model),
        input_tokens=input_tokens,
        output_tokens=0,
        total_tokens=input_tokens,
        estimated_cost_usd=cost,
        latency_seconds=0.0,
        request_id=request_id,
        is_dry_run=True,
    )


def _completion_kwargs(model: str, messages: list[dict], c: CallConstraints) -> dict:
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "timeout": c.timeout_seconds,
        "num_retries": 0,
    }
    if c.max_tokens:
        kwargs["max_tokens"] = c.max_tokens
    if c.temperature is not None:
        kwargs["temperature"] = c.temperature
    if c.response_format == "json":
        kwargs["response_format"] = {"type": "json_object"}
    return kwargs


def _message_content(message) -> str:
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


def _response_from_completion(
    response,
    model: str,
    request_id: str,
    t0: float,
) -> LLMResponse:
    latency = time.perf_counter() - t0
    usage = response.usage or {}
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    try:
        cost = completion_cost(completion_response=response)
    except Exception:
        cost = 0.0
    return LLMResponse(
        content=_message_content(response.choices[0].message),
        model=model,
        provider=_extract_provider(model),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        estimated_cost_usd=cost,
        latency_seconds=latency,
        request_id=request_id,
        raw=response.model_dump() if hasattr(response, "model_dump") else {},
    )


def _retry_decorator(c: CallConstraints):
    import tenacity

    return tenacity.retry(
        stop=tenacity.stop_after_attempt(c.retries + 1),
        wait=tenacity.wait_exponential(multiplier=c.retry_backoff_base, min=0.5, max=60)
        + tenacity.wait_random(0, 1),
        retry=tenacity.retry_if_exception_type((
            litellm.exceptions.RateLimitError,
            litellm.exceptions.ServiceUnavailableError,
            litellm.exceptions.APIConnectionError,
        )),
        reraise=True,
    )


def _execute_completion(
    kwargs: dict,
    model: str,
    request_id: str,
    c: CallConstraints,
) -> Union[LLMResponse, LLMError]:
    @_retry_decorator(c)
    def _do_call():
        return litellm.completion(**kwargs)

    t0 = time.perf_counter()
    try:
        response = _do_call()
    except litellm.exceptions.AuthenticationError as exc:
        return _map_litellm_exception(exc, model, request_id, 0)
    except litellm.exceptions.RateLimitError as exc:
        return _map_litellm_exception(exc, model, request_id, c.retries)
    except litellm.exceptions.Timeout as exc:
        return _map_litellm_exception(exc, model, request_id, 0)
    except Exception as exc:
        return _map_litellm_exception(exc, model, request_id, c.retries)
    return _response_from_completion(response, model, request_id, t0)


async def _execute_acompletion(
    kwargs: dict,
    model: str,
    request_id: str,
    c: CallConstraints,
) -> Union[LLMResponse, LLMError]:
    @_retry_decorator(c)
    async def _do_call():
        return await litellm.acompletion(**kwargs)

    t0 = time.perf_counter()
    try:
        response = await _do_call()
    except litellm.exceptions.AuthenticationError as exc:
        return _map_litellm_exception(exc, model, request_id, 0)
    except litellm.exceptions.RateLimitError as exc:
        return _map_litellm_exception(exc, model, request_id, c.retries)
    except litellm.exceptions.Timeout as exc:
        return _map_litellm_exception(exc, model, request_id, 0)
    except Exception as exc:
        return _map_litellm_exception(exc, model, request_id, c.retries)
    return _response_from_completion(response, model, request_id, t0)


# ── Core call ─────────────────────────────────────────────────────────────────

def call(
    model: str,
    input: str | list[InputPart],
    system: str | None = None,
    history: list[Message] | None = None,
    constraints: CallConstraints | None = None,
    dry_run: bool = False,
) -> Union[LLMResponse, LLMError]:
    c = constraints or CallConstraints()
    model = resolve_model(model)
    _ensure_model_recognized(model)
    request_id = str(uuid.uuid4())

    err = _validate(model, input, c, request_id, history)
    if err:
        return err

    messages = _build_messages(input, system, history)

    if dry_run:
        return _dry_run_response(model, messages, request_id)

    err = _check_budget(model, messages, c, request_id)
    if err:
        return err

    return _execute_completion(
        _completion_kwargs(model, messages, c), model, request_id, c
    )


# ── Async variant ─────────────────────────────────────────────────────────────

async def acall(
    model: str,
    input: str | list[InputPart],
    system: str | None = None,
    history: list[Message] | None = None,
    constraints: CallConstraints | None = None,
    dry_run: bool = False,
) -> Union[LLMResponse, LLMError]:
    c = constraints or CallConstraints()
    model = resolve_model(model)
    _ensure_model_recognized(model)
    request_id = str(uuid.uuid4())

    err = _validate(model, input, c, request_id, history)
    if err:
        return err

    messages = _build_messages(input, system, history)

    if dry_run:
        return _dry_run_response(model, messages, request_id)

    err = _check_budget(model, messages, c, request_id)
    if err:
        return err

    return await _execute_acompletion(
        _completion_kwargs(model, messages, c), model, request_id, c
    )
