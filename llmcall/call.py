"""Public call() and acall() entry points."""
from __future__ import annotations

import uuid

import litellm
from litellm import completion_cost, token_counter

from .models import CallConstraints, InputPart, LLMError, LLMResponse, Message
from ._providers import get_context_window, resolve_model
from ._messages import build_messages, validate_input
from ._completion import (
    check_budget,
    completion_kwargs,
    dry_run_response,
    execute_async,
    execute_sync,
)

# Re-exported for tests that patch llmcall.call.{token_counter,completion_cost,get_context_window}
__all__ = ["call", "acall", "token_counter", "completion_cost", "get_context_window"]


def _ensure_model_recognized(model: str) -> None:
    try:
        litellm.utils.get_llm_provider(model)
    except Exception as exc:
        raise ValueError(
            f"Unrecognized model string: '{model}'. Check LiteLLM model list."
        ) from exc


def _prepare(
    model: str,
    input: str | list[InputPart],
    system: str | None,
    history: list[Message] | None,
    constraints: CallConstraints | None,
) -> tuple[str, list[dict], CallConstraints, str, LLMError | None]:
    c = constraints or CallConstraints()
    model = resolve_model(model)
    _ensure_model_recognized(model)
    request_id = str(uuid.uuid4())

    err = validate_input(model, input, request_id, history)
    if err:
        return model, [], c, request_id, err

    messages = build_messages(input, system, history)
    return model, messages, c, request_id, None


def call(
    model: str,
    input: str | list[InputPart],
    system: str | None = None,
    history: list[Message] | None = None,
    constraints: CallConstraints | None = None,
    dry_run: bool = False,
) -> LLMResponse | LLMError:
    model, messages, c, request_id, err = _prepare(
        model, input, system, history, constraints
    )
    if err:
        return err

    if dry_run:
        return dry_run_response(model, messages, request_id)

    err = check_budget(model, messages, c, request_id)
    if err:
        return err

    return execute_sync(
        lambda: litellm.completion(**completion_kwargs(model, messages, c)),
        model,
        request_id,
        c,
    )


async def acall(
    model: str,
    input: str | list[InputPart],
    system: str | None = None,
    history: list[Message] | None = None,
    constraints: CallConstraints | None = None,
    dry_run: bool = False,
) -> LLMResponse | LLMError:
    model, messages, c, request_id, err = _prepare(
        model, input, system, history, constraints
    )
    if err:
        return err

    if dry_run:
        return dry_run_response(model, messages, request_id)

    err = check_budget(model, messages, c, request_id)
    if err:
        return err

    kwargs = completion_kwargs(model, messages, c)
    return await execute_async(
        lambda: litellm.acompletion(**kwargs),
        model,
        request_id,
        c,
    )
