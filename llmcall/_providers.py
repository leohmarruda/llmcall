"""
llmcall._providers — Provider resolution and capability metadata.
Thin registry over LiteLLM's model_cost map.
"""
from __future__ import annotations
import litellm
from .models import ModelInfo

# Models known to support vision input. LiteLLM doesn't expose this uniformly.
# Extend as needed. Checked before dispatch — raises LLMError("invalid_input") if violated.
_VISION_MODELS: set[str] = {
    "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
    "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5",
    "gemini/gemini-1.5-pro", "gemini/gemini-1.5-flash", "gemini/gemini-2.5-pro",
    "openrouter/openai/gpt-4o", "openrouter/anthropic/claude-sonnet-4",
    "openrouter/google/gemini-2.5-pro",
}

# OpenRouter passthrough for Kimi and Qwen
_OPENROUTER_ALIASES: dict[str, str] = {
    "kimi": "openrouter/moonshotai/moonshot-v1-8k",
    "qwen": "openrouter/qwen/qwen-2.5-72b-instruct",
}


def resolve_model(model: str) -> str:
    """Resolve alias shortcuts to full LiteLLM model strings."""
    return _OPENROUTER_ALIASES.get(model, model)


def supports_vision(model: str) -> bool:
    """Return True if the model is known to accept image inputs."""
    resolved = resolve_model(model)
    # Check exact match or prefix match (e.g. "openrouter/anthropic/..." variants)
    return any(resolved == m or resolved.startswith(m) for m in _VISION_MODELS)


def get_context_window(model: str) -> int | None:
    """Return max context window for model from LiteLLM's data, or None if unknown."""
    try:
        info = litellm.get_model_info(model)
        return info.get("max_input_tokens") or info.get("max_tokens")
    except Exception:
        return None


def get_model_info(model: str) -> ModelInfo | None:
    """Return ModelInfo for model string, or None if not in LiteLLM's registry."""
    try:
        info = litellm.get_model_info(model)
    except Exception:
        return None

    provider = model.split("/")[0] if "/" in model else "unknown"
    return ModelInfo(
        model_id=model,
        provider=provider,
        context_window=info.get("max_input_tokens", 0) or 0,
        input_cost_per_1k_tokens=(info.get("input_cost_per_token", 0) or 0) * 1000,
        output_cost_per_1k_tokens=(info.get("output_cost_per_token", 0) or 0) * 1000,
        supports_vision=supports_vision(model),
        supports_json_mode=info.get("supports_response_schema", False),
    )


def list_models(provider: str | None = None) -> list[ModelInfo]:
    """Return all models in LiteLLM's registry, optionally filtered by provider prefix."""
    try:
        cost_map = litellm.model_cost
    except Exception:
        return []

    results = []
    for model_id in cost_map:
        if provider and not model_id.startswith(provider):
            continue
        info = get_model_info(model_id)
        if info:
            results.append(info)
    return results
