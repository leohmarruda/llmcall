# llmcall

Thin, typed wrapper over [LiteLLM](https://github.com/BerriAI/litellm). Unified LLM calls
with retry, budget guardrails, and output helpers.

## Install

```bash
pip install -e ".[dev,pdf]"   # from repo root (includes litellm, tenacity, pytest)
```

## Supported providers

| Provider | Model prefix example |
|---|---|
| OpenAI | `openai/gpt-4o` |
| Anthropic | `anthropic/claude-sonnet-4-6` |
| Gemini | `gemini/gemini-2.5-pro` |
| OpenRouter | `openrouter/openai/gpt-4o` |
| xAI | `xai/grok-2` |
| Qwen | `openrouter/qwen/qwen-2.5-72b-instruct` or shortcut `"qwen"` |
| Kimi | `openrouter/moonshotai/moonshot-v1-8k` or shortcut `"kimi"` |

## Usage

```python
import os
import llmcall
from llmcall import CallConstraints

os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."

# Simple call
result = llmcall.call("anthropic/claude-sonnet-4-6", "Summarize quantum entanglement.")

if isinstance(result, llmcall.LLMError):
    print(f"Error: {result.error_type} — {result.message}")
else:
    print(result.content)
    print(f"Cost: ${result.estimated_cost_usd:.6f} | Tokens: {result.total_tokens}")

# With constraints
result = llmcall.call(
    "openai/gpt-4o",
    "Explain SOLID principles.",
    constraints=CallConstraints(
        max_tokens=500,
        timeout_seconds=15,
        retries=2,
        max_cost_usd=0.01,
        response_format="json",
    ),
)

# Dry run — estimate cost without calling the API
estimate = llmcall.call("anthropic/claude-sonnet-4-6", "Long document...", dry_run=True)
print(f"Estimated: ${estimate.estimated_cost_usd:.6f}")

# Vision input
from llmcall import InputPart
import base64

with open("chart.png", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

result = llmcall.call(
    "openai/gpt-4o",
    [
        InputPart(type="text", content="Describe this chart."),
        InputPart(type="image", content=img_b64, mime_type="image/png"),
    ],
)

# Save output
from llmcall import save_output
save_output(result, "output/summary.md")
save_output(result, "output/summary.pdf")
save_output(result, "output/summary.json")

# Session (manages history)
session = llmcall.Session("openai/gpt-4o", system="You are a concise technical writer.")
r1 = session.send("What is a mutex?")
r2 = session.send("Give a Python example.")
print(f"Session total cost: ${session.total_cost():.6f}")

# Async
import asyncio
result = asyncio.run(llmcall.acall("openai/gpt-4o", "Hello async world."))
```

## Error types

| error_type | Meaning |
|---|---|
| `budget_exceeded` | Estimated cost > `max_cost_usd` |
| `context_exceeded` | Input tokens > model context window |
| `invalid_input` | Image on non-vision model, missing file, etc. |
| `auth` | Bad API key (not retried) |
| `rate_limit` | 429 after all retries |
| `timeout` | Call exceeded `timeout_seconds` |
| `provider_error` | 5xx after all retries |

`ValueError` is raised (not returned) for unrecognized model strings — that's a programmer error.

## Environment variables

```
OPENAI_API_KEY
ANTHROPIC_API_KEY
GEMINI_API_KEY
OPENROUTER_API_KEY      # required for Qwen, Kimi, and openrouter/* models
XAI_API_KEY
```

## Tests

```bash
pip install -e ".[dev,pdf]"
pytest tests/ -v
```
