"""Input normalization and pre-call validation."""
from __future__ import annotations

import base64
from pathlib import Path

from litellm import token_counter

from .models import CallConstraints, InputPart, LLMError, Message
from ._providers import extract_provider, get_context_window, supports_vision


def build_litellm_content(input: str | list[InputPart]) -> str | list[dict]:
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
            encoded = base64.b64encode(fp.read_bytes()).decode()
            mime = part.mime_type or "application/octet-stream"
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            })
    return parts


def build_messages(
    input: str | list[InputPart],
    system: str | None,
    history: list[Message] | None,
) -> list[dict]:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    for msg in (history or []):
        content = (
            build_litellm_content(msg.content)
            if isinstance(msg.content, list)
            else msg.content
        )
        messages.append({"role": msg.role, "content": content})
    messages.append({"role": "user", "content": build_litellm_content(input)})
    return messages


def collect_input_parts(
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


def text_for_context_check(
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


def validate_input(
    model: str,
    input: str | list[InputPart],
    request_id: str,
    history: list[Message] | None = None,
) -> LLMError | None:
    provider = extract_provider(model)
    parts = collect_input_parts(input, history)

    if any(p.type in ("image", "file") for p in parts) and not supports_vision(model):
        return LLMError(
            error_type="invalid_input",
            message=f"Model '{model}' does not support image/file inputs.",
            provider=provider,
            model=model,
            request_id=request_id,
            retries_attempted=0,
        )

    for part in parts:
        if part.type == "file" and not Path(part.content).exists():
            return LLMError(
                error_type="invalid_input",
                message=f"File not found: {part.content}",
                provider=provider,
                model=model,
                request_id=request_id,
                retries_attempted=0,
            )

    ctx = get_context_window(model)
    if ctx:
        text_content = text_for_context_check(input, history)
        try:
            tokens = token_counter(model=model, text=text_content)
            if tokens > ctx:
                return LLMError(
                    error_type="context_exceeded",
                    message=(
                        f"Estimated input tokens ({tokens}) exceeds context window ({ctx})."
                    ),
                    provider=provider,
                    model=model,
                    request_id=request_id,
                    retries_attempted=0,
                )
        except Exception:
            pass

    return None
