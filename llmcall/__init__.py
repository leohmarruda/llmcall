"""
llmcall — Thin, typed wrapper over LiteLLM.
Unified LLM calls across OpenAI, Anthropic, Gemini, OpenRouter, xAI, Qwen, Kimi.
"""
from .call import call, acall
from .session import Session
from .output import save_output
from ._providers import list_models, get_model_info
from .models import (
    CallConstraints,
    InputPart,
    Message,
    LLMResponse,
    LLMError,
    ModelInfo,
)
from ._tokens import count_tokens, estimate_cost
from .wire import (PreparedRequest, ParsedResponse, WireParams, build_calls, build_request,
                   parse_response, plan_route)

__version__ = "0.1.0"
__all__ = [
    "call", "acall",
    "Session",
    "save_output",
    "list_models", "get_model_info",
    "count_tokens", "estimate_cost",
    "CallConstraints", "InputPart", "Message",
    "LLMResponse", "LLMError", "ModelInfo",
    "PreparedRequest", "ParsedResponse", "WireParams",
    "build_calls", "build_request", "parse_response", "plan_route",
]
