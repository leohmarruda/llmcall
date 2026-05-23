"""Live smoke tests — real API calls using keys from repo-root .env.

Run:
    pytest tests/test_live.py -v -s

Providers without a key in .env are skipped automatically.
Requires: pip install -e ".[dev,pdf]"
"""
from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path

import pytest

import llmcall
from llmcall import CallConstraints, InputPart, Session, acall, save_output

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"

PROMPT = "Reply with exactly one word: ok"

# Valid 1x1 PNG — minimal vision payload
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
    "DwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

PROVIDER_CASES = [
    ("openai", "OPENAI_API_KEY", "openai/gpt-4o-mini", 16),
    ("anthropic", "ANTHROPIC_API_KEY", "anthropic/claude-haiku-4-5", 16),
    ("gemini", "GEMINI_API_KEY", "gemini/gemini-2.0-flash", 16),
    ("openrouter", "OPENROUTER_API_KEY", "openrouter/openai/gpt-4o-mini", 16),
    ("xai", "XAI_API_KEY", "xai/grok-3-mini", 16),
    ("qwen", "OPENROUTER_API_KEY", "qwen", 16),
    # Kimi K2.5 uses reasoning tokens — needs a higher cap for visible content
    ("kimi", "OPENROUTER_API_KEY", "openrouter/moonshotai/kimi-k2.5", 64),
]

VISION_MODEL_CASES = [
    ("OPENROUTER_API_KEY", "openrouter/openai/gpt-4o"),
    ("GEMINI_API_KEY", "gemini/gemini-2.0-flash"),
]

PROVIDERS = [pytest.param(*case, id=case[0]) for case in PROVIDER_CASES]


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        value = value.split("#", 1)[0].strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def _has_key(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def _assert_response(result: llmcall.LLMResponse | llmcall.LLMError, model: str) -> None:
    assert isinstance(result, llmcall.LLMResponse), (
        f"{model}: {getattr(result, 'error_type', type(result))} — "
        f"{getattr(result, 'message', result)}"
    )
    assert result.content.strip()
    assert result.total_tokens > 0
    assert result.estimated_cost_usd >= 0.0


def _first_available_model() -> tuple[str, str] | None:
    for _provider, env_var, model, _max_tokens in PROVIDER_CASES:
        if _has_key(env_var):
            return env_var, model
    return None


def _skip_if_account_issue(result: llmcall.LLMError, model: str) -> None:
    msg = result.message.lower()
    if any(term in msg for term in ("credit balance", "billing", "insufficient", "quota")):
        pytest.skip(f"{model}: account issue — {result.message[:120]}")


def _first_available_vision_model() -> tuple[str, str] | None:
    for env_var, model in VISION_MODEL_CASES:
        if _has_key(env_var):
            return env_var, model
    return None


@pytest.fixture(scope="module", autouse=True)
def _load_dotenv() -> None:
    _load_env_file(ENV_FILE)


pytestmark = pytest.mark.live


@pytest.mark.parametrize("provider,env_var,model,max_tokens", PROVIDERS)
def test_provider_call(
    provider: str, env_var: str, model: str, max_tokens: int
) -> None:
    if not _has_key(env_var):
        pytest.skip(f"{env_var} not set in .env")
    result = llmcall.call(
        model, PROMPT, constraints=CallConstraints(max_tokens=max_tokens)
    )
    if isinstance(result, llmcall.LLMError):
        _skip_if_account_issue(result, model)
    _assert_response(result, model)
    print(f"\n[{provider}] {result.content!r} | ${result.estimated_cost_usd:.6f}")


def test_dry_run() -> None:
    result = llmcall.call("openai/gpt-4o-mini", PROMPT, dry_run=True)
    assert isinstance(result, llmcall.LLMResponse)
    assert result.is_dry_run is True
    assert result.content == ""
    assert result.latency_seconds == 0.0
    assert result.input_tokens > 0


def test_constraints_json() -> None:
    available = _first_available_model()
    if available is None:
        pytest.skip("No API keys in .env")
    _env_var, model = available
    result = llmcall.call(
        model,
        'Return JSON only: {"status":"ok"}',
        constraints=CallConstraints(max_tokens=32, response_format="json"),
    )
    _assert_response(result, model)
    assert "ok" in result.content.lower()


def test_session() -> None:
    available = _first_available_model()
    if available is None:
        pytest.skip("No API keys in .env")
    _env_var, model = available
    session = Session(
        model,
        system="Reply in one word.",
        constraints=CallConstraints(max_tokens=16),
    )
    r1 = session.send(PROMPT)
    _assert_response(r1, model)
    r2 = session.send("Same again.")
    _assert_response(r2, model)
    assert len(session.history) == 4
    assert session.total_cost() > 0


def test_acall() -> None:
    available = _first_available_model()
    if available is None:
        pytest.skip("No API keys in .env")
    _env_var, model = available
    result = asyncio.run(
        acall(model, PROMPT, constraints=CallConstraints(max_tokens=16))
    )
    _assert_response(result, model)


def test_save_output(tmp_path: Path) -> None:
    available = _first_available_model()
    if available is None:
        pytest.skip("No API keys in .env")
    _env_var, model = available
    result = llmcall.call(model, PROMPT, constraints=CallConstraints(max_tokens=16))
    _assert_response(result, model)

    json_path = save_output(result, tmp_path / "out.json")
    md_path = save_output(result, tmp_path / "out.md")
    assert json_path.read_text(encoding="utf-8")
    assert result.content in md_path.read_text(encoding="utf-8")

    pytest.importorskip("fpdf")
    pdf_path = save_output(result, tmp_path / "out.pdf")
    assert pdf_path.stat().st_size > 0


def _write_tiny_png(path: Path) -> None:
    path.write_bytes(base64.b64decode(TINY_PNG_B64))


def test_image_input() -> None:
    available = _first_available_vision_model()
    if available is None:
        pytest.skip("No vision-capable provider key in .env")
    _env_var, model = available
    result = llmcall.call(
        model,
        [
            InputPart(type="text", content="One word: what color is this image?"),
            InputPart(type="image", content=TINY_PNG_B64, mime_type="image/png"),
        ],
        constraints=CallConstraints(max_tokens=32),
    )
    _assert_response(result, model)
    print(f"\n[image] {result.content!r} | ${result.estimated_cost_usd:.6f}")


def test_file_attachment(tmp_path: Path) -> None:
    available = _first_available_vision_model()
    if available is None:
        pytest.skip("No vision-capable provider key in .env")
    _env_var, model = available

    attachment = tmp_path / "dot.png"
    _write_tiny_png(attachment)

    result = llmcall.call(
        model,
        [
            InputPart(
                type="text",
                content="One word: what color is this attached image?",
            ),
            InputPart(type="file", content=str(attachment), mime_type="image/png"),
        ],
        constraints=CallConstraints(max_tokens=32),
    )
    _assert_response(result, model)
    print(f"\n[file] {result.content!r} | ${result.estimated_cost_usd:.6f}")
