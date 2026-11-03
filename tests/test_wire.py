"""wire.py: routing, request building and response parsing. No network, no keys."""
from __future__ import annotations

import pytest

from llmcall.wire import (
    Route,
    WireParams,
    build_calls,
    build_request,
    direct_route,
    parse_response,
    plan_route,
)

MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Say hi"},
]
PARAMS = WireParams(temperature=0.0, max_tokens=256)


# -- routing -------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id, provider, native",
    [
        ("openai/gpt-4o-mini", "openai", "gpt-4o-mini"),
        ("google/gemini-2.5-flash", "gemini", "gemini-2.5-flash"),
        ("anthropic/claude-sonnet-4.5", "anthropic", "claude-sonnet-4-5"),
        ("anthropic/claude-3.5-haiku", "anthropic", "claude-3-5-haiku-latest"),
        ("anthropic/claude-3-opus-latest", "anthropic", "claude-3-opus-latest"),
    ],
)
def test_direct_route_maps_names(model_id, provider, native):
    route = direct_route(model_id)
    assert route is not None
    assert (route.provider, route.native_model) == (provider, native)


@pytest.mark.parametrize(
    "model_id",
    ["openai/gpt-4o:free", "anthropic/claude-x:thinking", "google/gemma-3", "meta-llama/llama-3", "noslash"],
)
def test_direct_route_refuses_unsafe_names(model_id):
    assert direct_route(model_id) is None


def test_direct_provider_first_with_gateway_fallback():
    plan = plan_route("openai/gpt-4o-mini", ["openai", "openrouter"])
    assert plan.ok and plan.primary.provider == "openai"
    assert plan.fallback is not None and plan.fallback.provider == "openrouter"
    assert plan.fallback.native_model == "openai/gpt-4o-mini"


def test_gateway_only_when_no_direct_key():
    plan = plan_route("openai/gpt-4o-mini", ["openrouter"])
    assert plan.ok and plan.primary.provider == "openrouter" and plan.fallback is None


def test_other_vendors_need_the_gateway():
    plan = plan_route("meta-llama/llama-3", ["openai"])
    assert not plan.ok
    assert "OpenRouter key" in plan.message and "meta-llama/llama-3" in plan.message


def test_message_names_the_direct_provider_too():
    plan = plan_route("anthropic/claude-sonnet-4.5", [])
    assert not plan.ok and "Anthropic key or an OpenRouter key" in plan.message


# -- building ------------------------------------------------------------


def test_openai_request_uses_max_completion_tokens_and_bearer_auth():
    req = build_request(Route(provider="openai", native_model="gpt-4o-mini"), MESSAGES, PARAMS)
    assert req.url == "https://api.openai.com/v1/chat/completions"
    assert req.auth.header == "Authorization" and req.auth.prefix == "Bearer "
    assert req.body["max_completion_tokens"] == 256 and req.body["temperature"] == 0.0
    assert "max_tokens" not in req.body


@pytest.mark.parametrize("model", ["o3-mini", "gpt-5-mini"])
def test_fixed_temperature_models_omit_temperature(model):
    req = build_request(Route(provider="openai", native_model=model), MESSAGES, PARAMS)
    assert "temperature" not in req.body


def test_json_mode():
    params = WireParams(response_format="json")
    openai = build_request(Route(provider="openai", native_model="gpt-4o-mini"), MESSAGES, params)
    assert openai.body["response_format"] == {"type": "json_object"}
    gemini = build_request(Route(provider="gemini", native_model="gemini-x"), MESSAGES, params)
    assert gemini.body["generationConfig"]["responseMimeType"] == "application/json"


def test_anthropic_splits_system_and_adds_browser_opt_in():
    req = build_request(Route(provider="anthropic", native_model="claude-sonnet-4-5"), MESSAGES, PARAMS)
    assert req.body["system"] == "Be brief."
    assert req.body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert req.auth.header == "x-api-key"
    assert req.headers["anthropic-dangerous-direct-browser-access"] == "true"
    assert req.headers["anthropic-version"] == "2023-06-01"


def test_gemini_key_goes_in_a_header_not_the_url():
    req = build_request(Route(provider="gemini", native_model="gemini-3.8-flash"), MESSAGES, PARAMS)
    assert req.url.endswith("/models/gemini-3.8-flash:generateContent")
    assert "key=" not in req.url
    assert req.auth.header == "x-goog-api-key"
    assert req.body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert req.body["contents"] == [{"role": "user", "parts": [{"text": "Say hi"}]}]
    assert req.body["generationConfig"]["maxOutputTokens"] == 256


def test_gemini_maps_assistant_to_model_role():
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    req = build_request(Route(provider="gemini", native_model="gemini-x"), messages, PARAMS)
    assert [c["role"] for c in req.body["contents"]] == ["user", "model"]


def test_openrouter_title_header_only_when_asked_and_only_there():
    gw = build_request(
        Route(provider="openrouter", native_model="a/b"), MESSAGES, PARAMS, openrouter_title="Benchtask"
    )
    assert gw.headers == {"X-Title": "Benchtask"}
    other = build_request(
        Route(provider="anthropic", native_model="claude-x"), MESSAGES, PARAMS, openrouter_title="Benchtask"
    )
    assert "X-Title" not in other.headers


def test_no_request_ever_contains_a_key_field():
    for provider, model in [
        ("openai", "gpt-4o"),
        ("anthropic", "claude-x"),
        ("gemini", "gemini-x"),
        ("openrouter", "a/b"),
    ]:
        text = build_request(Route(provider=provider, native_model=model), MESSAGES, PARAMS).model_dump_json().lower()
        assert "api_key" not in text and "bearer sk" not in text


# -- fallbacks -----------------------------------------------------------


def test_build_calls_raises_the_user_facing_message():
    with pytest.raises(ValueError, match="No key available for meta-llama/llama-3"):
        build_calls("meta-llama/llama-3", ["openai"], MESSAGES, PARAMS)


def test_temperature_and_gateway_fallbacks():
    req = build_calls("anthropic/claude-haiku-5.5", ["anthropic", "openrouter"], MESSAGES, PARAMS)
    assert req.provider == "anthropic" and req.body["model"] == "claude-haiku-5-5"

    temp, gateway = req.fallbacks
    assert temp.on_status == [400] and temp.message_contains == "temperature"
    assert "temperature" not in temp.request.body and temp.request.provider == "anthropic"
    # After dropping temperature, an unknown model still falls back to the gateway.
    assert [f.on_status for f in temp.request.fallbacks] == [[404]]

    assert gateway.on_status == [404] and gateway.request.provider == "openrouter"
    assert gateway.request.body["model"] == "anthropic/claude-haiku-5.5"


def test_no_gateway_fallback_without_an_openrouter_key():
    req = build_calls("anthropic/claude-haiku-5.5", ["anthropic"], MESSAGES, PARAMS)
    assert [f.on_status for f in req.fallbacks] == [[400]]
    assert req.fallbacks[0].request.fallbacks == []


def test_no_temperature_fallback_when_none_is_sent():
    req = build_calls("openai/gpt-5-mini", ["openai"], MESSAGES, PARAMS)
    assert req.fallbacks == []


def test_gemini_temperature_fallback_edits_generation_config():
    req = build_calls("google/gemini-3.8-flash", ["gemini"], MESSAGES, PARAMS)
    dropped = req.fallbacks[0].request
    assert "temperature" not in dropped.body["generationConfig"]
    assert dropped.body["generationConfig"]["maxOutputTokens"] == 256
    # The original request is untouched.
    assert req.body["generationConfig"]["temperature"] == 0.0


# -- parsing -------------------------------------------------------------


def test_parse_openai_style():
    body = {
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }
    for provider in ("openai", "openrouter"):
        parsed = parse_response(provider, 200, body)
        assert parsed.ok and parsed.output == "hi" and parsed.finish_reason == "stop"
        assert (parsed.input_tokens, parsed.output_tokens) == (12, 3)


def test_parse_anthropic_joins_text_blocks_only():
    body = {
        "content": [
            {"type": "thinking", "thinking": "..."},
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 7},
    }
    parsed = parse_response("anthropic", 200, body)
    assert parsed.ok and parsed.output == "ab" and parsed.finish_reason == "end_turn"
    assert (parsed.input_tokens, parsed.output_tokens) == (5, 7)


def test_parse_gemini_counts_thinking_tokens_as_output():
    body = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "thoughtsTokenCount": 30},
    }
    parsed = parse_response("gemini", 200, body)
    assert parsed.ok and parsed.output == "ok"
    assert (parsed.input_tokens, parsed.output_tokens) == (4, 32)


def test_gemini_without_usage_leaves_tokens_unknown():
    body = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
    parsed = parse_response("gemini", 200, body)
    assert parsed.output_tokens is None and parsed.input_tokens is None


def test_empty_output_with_token_limit_says_so():
    body = {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
    parsed = parse_response("gemini", 200, body)
    assert not parsed.ok and parsed.error_type == "provider"
    assert "Increase max tokens" in parsed.message


def test_empty_output_otherwise_reports_the_finish_reason():
    body = {"choices": [{"message": {"content": "  "}, "finish_reason": "content_filter"}]}
    parsed = parse_response("openai", 200, body)
    assert not parsed.ok and "content_filter" in parsed.message


@pytest.mark.parametrize(
    "status, error_type",
    [(401, "auth"), (403, "auth"), (429, "rate_limit"), (408, "timeout"), (504, "timeout"), (400, "provider"), (500, "provider")],
)
def test_error_classes(status, error_type):
    parsed = parse_response("openai", status, {"error": {"message": "nope"}})
    assert not parsed.ok and parsed.error_type == error_type
    assert parsed.message == f"HTTP {status}: nope"


def test_error_message_shapes():
    assert parse_response("x", 400, {"error": "plain"}).message == "HTTP 400: plain"
    assert parse_response("x", 400, {"message": "top"}).message == "HTTP 400: top"
    assert parse_response("x", 502, "<html>bad gateway</html>").message == "HTTP 502: <html>bad gateway</html>"
    assert parse_response("x", 500, {}).message == "HTTP 500: HTTP 500"


def test_unparsable_success_body_is_an_empty_response_not_a_crash():
    parsed = parse_response("openai", 200, "not json")
    assert not parsed.ok and "empty response" in parsed.message


def test_deepseek_routes_directly_and_builds_an_openai_style_request():
    plan = plan_route("deepseek/deepseek-v4-flash", ["deepseek", "openrouter"])
    assert plan.ok and plan.primary.provider == "deepseek"
    assert plan.primary.native_model == "deepseek-v4-flash"
    assert plan.fallback is not None and plan.fallback.provider == "openrouter"
    from llmcall.wire import WireParams, build_calls, parse_response

    request = build_calls("deepseek/deepseek-v4-flash", ["deepseek"], [{"role": "user", "content": "hi"}], WireParams())
    assert request.url == "https://api.deepseek.com/chat/completions"
    assert request.auth.header == "Authorization" and request.auth.prefix == "Bearer "
    body = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    assert parse_response("deepseek", 200, body).output == "ok"
