"""
llmcall.models — All public types.
Pydantic BaseModel throughout. LiteLLM already depends on pydantic>=2; no extra install.
"""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field


class CallConstraints(BaseModel):
    max_tokens: int | None = None
    timeout_seconds: float = 30.0
    retries: int = 3
    retry_backoff_base: float = 1.5       # base multiplier for exponential backoff
    max_cost_usd: float | None = None     # pre-call guard; LLMError if estimate exceeds
    temperature: float | None = None
    response_format: Literal["text", "json"] = "text"
    # Forwarded to LiteLLM as `reasoning_effort` when set; None leaves the provider default.
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    # Extra provider-specific kwargs forwarded verbatim to LiteLLM (e.g. {"thinking": {...}}).
    # Applied last, so they override the fields above.
    extra_params: dict | None = None


class InputPart(BaseModel):
    type: Literal["text", "image", "file"]
    content: str      # raw text | base64 string | local file path
    mime_type: str | None = None   # required for image and file


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[InputPart]


class LLMResponse(BaseModel):
    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_seconds: float            # 0.0 for dry_run
    request_id: str                   # uuid4, locally generated
    is_dry_run: bool = False
    raw: dict = Field(default_factory=dict)


class LLMError(BaseModel):
    error_type: Literal[
        "timeout", "rate_limit", "auth",
        "context_exceeded", "budget_exceeded",
        "provider_error", "invalid_input",
    ]
    message: str
    provider: str
    model: str
    request_id: str
    retries_attempted: int
    raw: dict | None = None


class ModelInfo(BaseModel):
    model_id: str
    provider: str
    context_window: int
    input_cost_per_1k_tokens: float
    output_cost_per_1k_tokens: float
    supports_vision: bool
    supports_json_mode: bool
