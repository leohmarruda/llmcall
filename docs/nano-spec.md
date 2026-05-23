# llmcall — Nano Spec

> Tier: Nano | Framework v1.6
> Status: Build complete — v0.1.0 closed.

---

## §1 — Define

**Problem:** Calling LLMs across multiple providers (OpenAI, Anthropic, Gemini, OpenRouter,
xAI, Qwen, Kimi) requires juggling different SDKs, inconsistent error shapes, no unified
retry logic, and no standard way to track token usage and cost per call. This module solves
it once, reusably across multiple projects.

**Success definition:** Given a model string, input (text + optional image/attachment),
and optional constraints, `llmcall.call()` returns a typed `LLMResponse` with content,
token counts, and cost — or a structured `LLMError` — without the caller needing to know
which provider is being used. `dry_run=True` returns cost estimation without making the call.
Output can be saved to JSON, Markdown, or PDF via `save_output()`.

**Non-goals:**
- No proxy server / no HTTP service layer (pure Python SDK)
- No output image generation (DALL-E, Imagen) in v1 — text and vision input only
- No agent loop or automated conversation management
- No GUI, CLI, or dashboard
- No persistent cost tracking / billing database
- No accumulated session budget (per-call budget only in v1)

**Riskiest assumption:** LiteLLM covers all target providers reliably enough that this
module can remain a thin wrapper — and its token counting is accurate enough for
budget guardrails. Kimi and Qwen accessed via OpenRouter if not natively supported.

---

## §2 — Spec

### 2.1 API surface

```python
from pathlib import Path
from typing import Literal
from pydantic import BaseModel

# ── Core call ────────────────────────────────────────────────────────────────

def call(
    model: str,                              # "openai/gpt-4o", "anthropic/claude-sonnet-4-6"
    input: str | list[InputPart],            # text string or multipart list
    system: str | None = None,
    history: list[Message] | None = None,    # read-only; caller manages state
    constraints: CallConstraints | None = None,
    dry_run: bool = False,                   # if True: estimate cost, skip API call
) -> LLMResponse | LLMError: ...

async def acall(                             # async variant — identical signature
    model: str,
    input: str | list[InputPart],
    system: str | None = None,
    history: list[Message] | None = None,
    constraints: CallConstraints | None = None,
    dry_run: bool = False,
) -> LLMResponse | LLMError: ...


# ── Session helper (optional, manages history append) ────────────────────────

class Session:
    def __init__(self, model: str, system: str | None = None,
                 constraints: CallConstraints | None = None): ...

    def send(self, input: str | list[InputPart],
             dry_run: bool = False) -> LLMResponse | LLMError: ...

    async def asend(self, input: str | list[InputPart],
                    dry_run: bool = False) -> LLMResponse | LLMError: ...

    @property
    def history(self) -> list[Message]: ...   # read-only view
    def reset(self) -> None: ...              # clear history, keep model/system/constraints
    def total_cost(self) -> float: ...        # sum of all successful call costs in session


# ── Output helpers ────────────────────────────────────────────────────────────

def save_output(
    response: LLMResponse,
    path: str | Path,
    format: Literal["auto", "json", "md", "pdf"] = "auto",
    # "auto" infers from file extension; raises ValueError if extension unknown
) -> Path: ...
# json → serializes full LLMResponse as JSON (model, tokens, cost, content, etc.)
# md   → writes response.content as-is (assumes model returned Markdown)
# pdf  → converts response.content (text/Markdown) to PDF via fpdf2


# ── Utility ───────────────────────────────────────────────────────────────────

def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float: ...
def count_tokens(model: str, text: str) -> int: ...
def list_models(provider: str | None = None) -> list[ModelInfo]: ...


# ── Types (Pydantic BaseModel throughout) ─────────────────────────────────────

class CallConstraints(BaseModel):
    max_tokens: int | None = None
    timeout_seconds: float = 30.0
    retries: int = 3
    retry_backoff_base: float = 1.5      # base for exponential backoff
    max_cost_usd: float | None = None    # pre-call guard; returns LLMError if exceeded
    temperature: float | None = None
    response_format: Literal["text", "json"] = "text"

class InputPart(BaseModel):
    type: Literal["text", "image", "file"]
    content: str          # raw text | base64 data | local file path
    mime_type: str | None = None   # required for image and file types

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[InputPart]

class LLMResponse(BaseModel):
    content: str                   # model output text
    model: str                     # resolved model string used
    provider: str                  # "openai" | "anthropic" | "openrouter" | etc.
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_seconds: float         # wall time of the API call; 0.0 on dry_run
    request_id: str                # uuid4 — local, not provider's ID
    is_dry_run: bool = False
    raw: dict = {}                 # full provider response for debug

class LLMError(BaseModel):
    error_type: Literal[
        "timeout", "rate_limit", "auth",
        "context_exceeded", "budget_exceeded",
        "provider_error", "invalid_input"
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
```

---

### 2.2 Edge cases and error contracts

| Input condition | Expected behavior |
|---|---|
| `dry_run=True` | Estimate tokens via `token_counter`, return `LLMResponse` with `is_dry_run=True`, `latency_seconds=0`, `content=""`. No API call. |
| `max_cost_usd` set, pre-call estimate exceeds it | Return `LLMError(error_type="budget_exceeded")` immediately. No API call. |
| Provider returns 429 (rate limit) | Retry up to `constraints.retries` with exponential backoff + jitter. If all fail → `LLMError("rate_limit")`. |
| Provider returns 401/403 | Return `LLMError("auth")`. Do not retry — retrying a bad key is waste. |
| Provider 5xx | Retry per policy → `LLMError("provider_error")` if all fail. |
| Timeout fires mid-call | Cancel, return `LLMError("timeout")`. |
| Input token count exceeds model context window | Return `LLMError("context_exceeded")` before call. |
| Image in `InputPart` but model doesn't support vision | Return `LLMError("invalid_input")` before call. |
| `response_format="json"` but output is not valid JSON | Return content as-is. No error. Caller decides. |
| `model` string not recognized by LiteLLM | Raise `ValueError` (programmer error, not `LLMError`). |
| `save_output(..., format="auto")` with unknown extension | Raise `ValueError`. |
| `save_output` called on an `LLMError` | Raise `TypeError`. Only `LLMResponse` is saveable. |
| `Session.total_cost()` with no successful calls yet | Return `0.0`. |
| history contains `InputPart` with `type="file"` and path doesn't exist | Return `LLMError("invalid_input")` before call. |

---

### 2.3 Dependencies

| Package | Version pin | Justification |
|---|---|---|
| `litellm` | `>=1.40,<2` | Provider abstraction, token counting, cost map. Already brings in pydantic + httpx. |
| `tenacity` | `>=8.0` | Exponential backoff + jitter. Cleaner than manual retry loops. |
| `fpdf2` | `>=2.7` | PDF generation from text/Markdown. Lightweight, no system deps. |
| `pydantic` | `>=2.0` (via litellm) | Typed models with validation. No extra install cost. |

**No extra install for async:** LiteLLM uses `httpx` with async support already.

**Kimi / Qwen:** Accessed via `openrouter/moonshotai/kimi-*` and `openrouter/qwen/*`.
No native provider module needed. Requires `OPENROUTER_API_KEY` env var.

---

### 2.4 Non-obvious design decisions

- **Pydantic over dataclasses.** LiteLLM already depends on Pydantic — zero marginal
  install cost. Gains: runtime validation, `.model_dump_json()` for free, schema generation.

- **`LLMResponse | LLMError` union return, no exceptions.** Callers in pipelines need
  to branch on error type without try/except. `ValueError` is still raised for programmer
  errors (bad model string, bad format arg) — those are bugs, not runtime conditions.

- **`request_id` generated locally (uuid4), not from provider.** Provider IDs are
  inconsistent across vendors. Local ID guarantees traceability in logs regardless.

- **Budget check uses pre-call estimation.** Exact token counting before call requires
  an extra API round-trip on some providers. LiteLLM's `token_counter` is close enough
  for guardrails. Actual cost always in `LLMResponse.estimated_cost_usd`.

- **`dry_run` returns a real `LLMResponse` (not a special type).** This lets callers
  test pipelines transparently — same code path, flag switched. `is_dry_run=True` field
  distinguishes it if needed.

- **`Session` is optional, not mandatory.** `call()` stays stateless. Session is a
  convenience wrapper for iterative/conversational use cases. It owns history append,
  nothing else.

- **`save_output` is a standalone function, not a method on `LLMResponse`.** Keeps the
  response model pure (no I/O). File saving is a separate concern.

- **No streaming in v1.** Streaming complicates the output contract (partial tokens,
  cost unknown until end). Defer to v2.

- **`fpdf2` for PDF, not `reportlab`.** fpdf2 has no binary deps, pure Python,
  sufficient for text-to-PDF. reportlab is heavier and overkill for this use.

---

## §3 — Build notes

- Core module: `llmcall/call.py`, `session.py`, `output.py`, `models.py`, `_providers.py`, `_utils.py`.
- Retries via tenacity on sync `call()` and async `acall()` (429 / 5xx / connection errors).
- Model validation: `get_llm_provider()` wrapped as `_ensure_model_recognized()` → `ValueError`.
- Tests: `tests/` with pytest + pytest-mock (no live API calls).
- PDF output optional via `pip install fpdf2` or `.[pdf]`.

---

## §4 — Close

**Riskiest assumption outcome:** LiteLLM v1.x covers target providers and token/cost helpers well enough for a thin wrapper. `get_llm_provider()` API changed (no `raise_exception`); validation uses try/except. Kimi/Qwen routed via OpenRouter aliases.

**Spec drift:**
- `estimate_cost` / `count_tokens` implemented in `_utils.py` with spec signatures (not raw LiteLLM re-exports).
- Vision capability uses a local allowlist in `_providers.py` (LiteLLM does not expose this uniformly).

**Known limitations:**
- No streaming (deferred v2).
- Context/budget checks are best-effort when LiteLLM cannot estimate tokens/cost.
- Vision allowlist must be extended manually for new multimodal models.

**DoD:** [x] All Nano close checklist items checked.
