"""
llmcall.wire — provider request/response handling with no network and no API key.

`acall` sends requests itself. A caller that must keep the key elsewhere (a browser, a CLI on
the user's machine) can instead ask this module to *build* the request, send it on its own,
and hand the raw HTTP answer back to *parse*. Everything that knows a provider's format lives
here: route choice, parameter rules, headers, body layout, token fields, error classes.

  plan_route(model_id, configured)        which provider serves a model
  build_calls(model_id, configured, ...)  a PreparedRequest with fallback rules
  parse_response(provider, status, body)  text, tokens, error class from the raw answer

Supported: openai, anthropic, gemini, deepseek, openrouter. Model ids are OpenRouter catalog ids
("vendor/model"); direct providers use their own names, mapped conservatively.
"""
from __future__ import annotations

import re
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field

Provider = Literal["openai", "anthropic", "gemini", "deepseek", "openrouter"]
ErrorType = Literal["auth", "rate_limit", "timeout", "provider"]

PROVIDERS: tuple[Provider, ...] = ("openai", "anthropic", "gemini", "deepseek", "openrouter")

PROVIDER_LABELS: dict[str, str] = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Google Gemini",
    "deepseek": "DeepSeek",
    "openrouter": "OpenRouter",
}

# o-series and gpt-5 models reject a custom temperature.
_FIXED_TEMPERATURE = re.compile(r"^(o\d|gpt-5)")
_SIMPLE_NAME = re.compile(r"^[a-z0-9][a-z0-9.\-_]*$")


# -- routing -------------------------------------------------------------


class Route(BaseModel):
    provider: Provider
    native_model: str


class RoutePlan(BaseModel):
    ok: bool
    primary: Route | None = None
    fallback: Route | None = None
    message: str | None = None


def direct_route(model_id: str) -> Route | None:
    """The provider that serves this model natively, or None when there is no safe mapping."""
    slash = model_id.find("/")
    if slash < 1:
        return None
    vendor, name = model_id[:slash], model_id[slash + 1 :]
    # Variants such as ":free", ":thinking" or ":extended" have no direct equivalent.
    if not _SIMPLE_NAME.match(name):
        return None
    if vendor == "openai":
        return Route(provider="openai", native_model=name)
    if vendor == "google":
        return Route(provider="gemini", native_model=name) if name.startswith("gemini-") else None
    if vendor == "deepseek":
        return Route(provider="deepseek", native_model=name) if name.startswith("deepseek-") else None
    if vendor == "anthropic":
        if not name.startswith("claude-"):
            return None
        # OpenRouter writes versions with dots ("claude-sonnet-4.5"); Anthropic uses dashes.
        dashed = name.replace(".", "-")
        # Legacy 3.x models are addressed through their "-latest" alias.
        if re.match(r"^claude-3", dashed) and not dashed.endswith("-latest"):
            dashed += "-latest"
        return Route(provider="anthropic", native_model=dashed)
    return None


def plan_route(model_id: str, configured: list[str] | tuple[str, ...]) -> RoutePlan:
    """Direct provider first when the user has its key; OpenRouter otherwise; else not ok."""
    has = set(configured)
    gateway = Route(provider="openrouter", native_model=model_id) if "openrouter" in has else None
    direct = direct_route(model_id)
    if direct and direct.provider in has:
        return RoutePlan(ok=True, primary=direct, fallback=gateway)
    if gateway:
        return RoutePlan(ok=True, primary=gateway)
    wanted = (
        f"a {PROVIDER_LABELS[direct.provider]} key or an OpenRouter key"
        if direct
        else "an OpenRouter key"
    )
    return RoutePlan(ok=False, message=f"No key available for {model_id}: add {wanted} in Settings.")


# -- request building ----------------------------------------------------


class WireParams(BaseModel):
    temperature: float = 0.0
    max_tokens: int = Field(default=4096, ge=1)
    response_format: Literal["text", "json"] = "text"


class Auth(BaseModel):
    """How the caller attaches its key: header name and an optional prefix ("Bearer ")."""

    header: str
    prefix: str = ""


class FallbackRule(BaseModel):
    """If the answer has one of these statuses (and, when set, a message containing the text),
    send `request` instead. A request may carry its own fallbacks."""

    on_status: list[int]
    message_contains: str | None = None
    request: "PreparedRequest"


class PreparedRequest(BaseModel):
    provider: Provider
    url: str
    method: Literal["POST"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    auth: Auth
    body: dict[str, Any]
    fallbacks: list[FallbackRule] = Field(default_factory=list)


FallbackRule.model_rebuild()


def _split_system(messages: list[dict]) -> tuple[str | None, list[dict]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    return (system or None), [m for m in messages if m["role"] != "system"]


def build_request(
    route: Route,
    messages: list[dict],
    params: WireParams,
    *,
    openrouter_title: str | None = None,
) -> PreparedRequest:
    """One provider request, without fallbacks. Contains no key."""
    model = route.native_model

    if route.provider == "openai":
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": params.max_tokens,
        }
        if not _FIXED_TEMPERATURE.match(model):
            body["temperature"] = params.temperature
        if params.response_format == "json":
            body["response_format"] = {"type": "json_object"}
        return PreparedRequest(
            provider="openai",
            url="https://api.openai.com/v1/chat/completions",
            auth=Auth(header="Authorization", prefix="Bearer "),
            body=body,
        )

    if route.provider == "deepseek":
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
        }
        if params.response_format == "json":
            body["response_format"] = {"type": "json_object"}
        return PreparedRequest(
            provider="deepseek",
            url="https://api.deepseek.com/chat/completions",
            auth=Auth(header="Authorization", prefix="Bearer "),
            body=body,
        )

    if route.provider == "openrouter":
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
        }
        if params.response_format == "json":
            body["response_format"] = {"type": "json_object"}
        headers = {"X-Title": openrouter_title} if openrouter_title else {}
        return PreparedRequest(
            provider="openrouter",
            url="https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            auth=Auth(header="Authorization", prefix="Bearer "),
            body=body,
        )

    if route.provider == "anthropic":
        system, rest = _split_system(messages)
        body = {
            "model": model,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "messages": rest,
        }
        if system:
            body["system"] = system
        return PreparedRequest(
            provider="anthropic",
            url="https://api.anthropic.com/v1/messages",
            headers={
                "anthropic-version": "2023-06-01",
                # Anthropic requires this explicit opt-in for calls made from a browser.
                "anthropic-dangerous-direct-browser-access": "true",
            },
            auth=Auth(header="x-api-key"),
            body=body,
        )

    # gemini
    system, rest = _split_system(messages)
    generation: dict[str, Any] = {
        "temperature": params.temperature,
        "maxOutputTokens": params.max_tokens,
    }
    if params.response_format == "json":
        generation["responseMimeType"] = "application/json"
    body = {
        "contents": [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in rest
        ],
        "generationConfig": generation,
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return PreparedRequest(
        provider="gemini",
        # The key goes in a header, not the URL, so it cannot end up in logs or history.
        url=f"https://generativelanguage.googleapis.com/v1beta/models/{quote(model, safe='')}:generateContent",
        auth=Auth(header="x-goog-api-key"),
        body=body,
    )


def _without_temperature(request: PreparedRequest) -> PreparedRequest | None:
    body = {k: v for k, v in request.body.items() if k != "temperature"}
    config = body.get("generationConfig")
    if isinstance(config, dict):
        body["generationConfig"] = {k: v for k, v in config.items() if k != "temperature"}
    if body == request.body:
        return None
    return request.model_copy(update={"body": body, "fallbacks": []})


def build_calls(
    model_id: str,
    configured: list[str] | tuple[str, ...],
    messages: list[dict],
    params: WireParams,
    *,
    openrouter_title: str | None = None,
) -> PreparedRequest:
    """The request for a model plus the rules for what to do when it fails.

    Raises ValueError (with the user-facing text) when no configured key can serve the model.
    Fallbacks, in order: retry without `temperature` when the model rejects it (newer Claude,
    o-series, gpt-5 ...); when a direct provider does not know the model (HTTP 404), use the
    OpenRouter gateway if the user has that key.
    """
    plan = plan_route(model_id, configured)
    if not plan.ok or plan.primary is None:
        raise ValueError(plan.message or f"No key available for {model_id}")

    def make(route: Route) -> PreparedRequest:
        return build_request(route, messages, params, openrouter_title=openrouter_title)

    primary = make(plan.primary)
    gateway_rule: FallbackRule | None = None
    if plan.fallback is not None:
        gateway_rule = FallbackRule(on_status=[404], request=make(plan.fallback))

    fallbacks: list[FallbackRule] = []
    dropped = _without_temperature(primary)
    if dropped is not None:
        if gateway_rule is not None:
            dropped = dropped.model_copy(update={"fallbacks": [gateway_rule]})
        fallbacks.append(
            FallbackRule(on_status=[400], message_contains="temperature", request=dropped)
        )
    if gateway_rule is not None:
        fallbacks.append(gateway_rule)
    return primary.model_copy(update={"fallbacks": fallbacks})


# -- response parsing ----------------------------------------------------


class ParsedResponse(BaseModel):
    ok: bool
    output: str = ""
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_type: ErrorType | None = None
    message: str | None = None


def _num(value: Any) -> int | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _obj(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _chat_completions(body: dict) -> ParsedResponse:
    choices = body.get("choices")
    choice = _obj(choices[0]) if isinstance(choices, list) and choices else {}
    usage = _obj(body.get("usage"))
    return ParsedResponse(
        ok=True,
        output=_str(_obj(choice.get("message")).get("content")) or "",
        finish_reason=_str(choice.get("finish_reason")),
        input_tokens=_num(usage.get("prompt_tokens")),
        output_tokens=_num(usage.get("completion_tokens")),
    )


def _anthropic(body: dict) -> ParsedResponse:
    content = body.get("content")
    blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"] if isinstance(content, list) else []
    usage = _obj(body.get("usage"))
    return ParsedResponse(
        ok=True,
        output="".join(_str(b.get("text")) or "" for b in blocks),
        finish_reason=_str(body.get("stop_reason")),
        input_tokens=_num(usage.get("input_tokens")),
        output_tokens=_num(usage.get("output_tokens")),
    )


def _gemini(body: dict) -> ParsedResponse:
    candidates = body.get("candidates")
    candidate = _obj(candidates[0]) if isinstance(candidates, list) and candidates else {}
    parts = _obj(candidate.get("content")).get("parts")
    text = "".join(_str(_obj(p).get("text")) or "" for p in parts) if isinstance(parts, list) else ""
    usage = _obj(body.get("usageMetadata"))
    candidate_tokens = _num(usage.get("candidatesTokenCount"))
    thought_tokens = _num(usage.get("thoughtsTokenCount"))
    # Reasoning tokens are billed as output but reported separately.
    output_tokens = None if candidate_tokens is None and thought_tokens is None else (candidate_tokens or 0) + (thought_tokens or 0)
    return ParsedResponse(
        ok=True,
        output=text,
        finish_reason=_str(candidate.get("finishReason")),
        input_tokens=_num(usage.get("promptTokenCount")),
        output_tokens=output_tokens,
    )


_PARSERS = {
    "openai": _chat_completions,
    "deepseek": _chat_completions,
    "openrouter": _chat_completions,
    "anthropic": _anthropic,
    "gemini": _gemini,
}


def classify_status(status: int) -> ErrorType:
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    if status in (408, 504):
        return "timeout"
    return "provider"


def _error_text(body: Any, status: int) -> str:
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and _str(error.get("message")):
            return error["message"]
        if _str(error):
            return error
        if _str(body.get("message")):
            return body["message"]
    if isinstance(body, str) and body.strip():
        return body[:300]
    return f"HTTP {status}"


def parse_response(provider: str, status: int, body: Any) -> ParsedResponse:
    """Turn a raw HTTP answer (status and decoded JSON, or text) into a normalized result."""
    if not 200 <= status < 300:
        return ParsedResponse(
            ok=False,
            error_type=classify_status(status),
            message=f"HTTP {status}: {_error_text(body, status)}",
        )
    parser = _PARSERS.get(provider)
    if parser is None:
        return ParsedResponse(ok=False, error_type="provider", message=f"Unknown provider: {provider}")
    parsed = parser(body if isinstance(body, dict) else {})
    if parsed.output.strip():
        return parsed
    if parsed.finish_reason in ("MAX_TOKENS", "length", "max_tokens"):
        why = "The model used its whole token limit before producing text. Increase max tokens."
    else:
        suffix = f" (finish reason: {parsed.finish_reason})" if parsed.finish_reason else ""
        why = f"The model returned an empty response{suffix}."
    return parsed.model_copy(update={"ok": False, "error_type": "provider", "message": why})
