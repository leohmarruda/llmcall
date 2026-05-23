"""Tests for save_output and Session — nano-spec §2.2."""
from __future__ import annotations

import json
import pytest

from llmcall import save_output
from llmcall.models import CallConstraints, LLMError, LLMResponse
from llmcall.session import Session
from tests.conftest import MODEL, sample_response


# ── save_output ───────────────────────────────────────────────────────────────

def test_save_output_json_writes_valid_json(tmp_path):
    path = save_output(sample_response(), tmp_path / "out.json", format="json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["content"].startswith("# Title")


def test_save_output_json_includes_tokens_and_cost(tmp_path):
    path = save_output(sample_response(), tmp_path / "out.json", format="json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["input_tokens"] == 10
    assert data["output_tokens"] == 5
    assert data["estimated_cost_usd"] == 0.002


def test_save_output_md_writes_content_verbatim(tmp_path):
    response = sample_response(content="plain markdown")
    path = save_output(response, tmp_path / "out.md", format="md")
    assert path.read_text(encoding="utf-8") == "plain markdown"


def test_save_output_pdf_creates_nonempty_file(tmp_path):
    path = save_output(sample_response(), tmp_path / "out.pdf", format="pdf")
    assert path.stat().st_size > 0
    assert path.read_bytes()[:4] == b"%PDF"


def test_save_output_auto_infers_format_from_extension(tmp_path):
    response = sample_response(content="auto test")
    json_path = save_output(response, tmp_path / "a.json")
    md_path = save_output(response, tmp_path / "b.md")
    pdf_path = save_output(response, tmp_path / "c.pdf")
    assert json.loads(json_path.read_text())["content"] == "auto test"
    assert md_path.read_text(encoding="utf-8") == "auto test"
    assert pdf_path.stat().st_size > 0


def test_save_output_auto_unknown_extension_raises_valueerror(tmp_path):
    with pytest.raises(ValueError):
        save_output(sample_response(), tmp_path / "out.xyz")


def test_save_output_on_llmerror_raises_typeerror():
    with pytest.raises(TypeError):
        save_output(
            LLMError(
                error_type="timeout",
                message="",
                provider="openai",
                model=MODEL,
                request_id="",
                retries_attempted=0,
            ),
            "out.json",
        )


def test_save_output_returns_path(tmp_path):
    path = save_output(sample_response(), tmp_path / "saved.json")
    assert path == tmp_path / "saved.json"
    assert path.is_file()


# ── Session ───────────────────────────────────────────────────────────────────

def _ok_response(content: str = "assistant", cost: float = 0.01) -> LLMResponse:
    return LLMResponse(
        content=content,
        model=MODEL,
        provider="openai",
        input_tokens=5,
        output_tokens=3,
        total_tokens=8,
        estimated_cost_usd=cost,
        latency_seconds=0.1,
        request_id="sess-req",
    )


def test_session_send_appends_to_history(mocker):
    mocker.patch("llmcall.session._call", return_value=_ok_response())
    session = Session(MODEL, system="sys")
    session.send("user question")
    history = session.history
    assert len(history) == 2
    assert history[0].role == "user" and history[0].content == "user question"
    assert history[1].role == "assistant" and history[1].content == "assistant"


def test_session_reset_clears_history(mocker):
    mocker.patch("llmcall.session._call", return_value=_ok_response())
    session = Session(MODEL)
    session.send("hi")
    session.reset()
    assert session.history == []


def test_session_reset_preserves_model_and_system(mocker):
    mocker.patch("llmcall.session._call", return_value=_ok_response())
    constraints = CallConstraints(max_tokens=100)
    session = Session(MODEL, system="keep me", constraints=constraints)
    session.send("hi")
    session.reset()
    assert session._model == MODEL
    assert session._system == "keep me"
    assert session._constraints == constraints


def test_session_total_cost_sums_successful_calls(mocker):
    mocker.patch("llmcall.session._call", side_effect=[
        _ok_response(cost=0.01),
        _ok_response(cost=0.02),
    ])
    session = Session(MODEL)
    session.send("one")
    session.send("two")
    assert session.total_cost() == pytest.approx(0.03)


def test_session_total_cost_excludes_errors(mocker):
    mocker.patch("llmcall.session._call", side_effect=[
        _ok_response(cost=0.05),
        LLMError(
            error_type="timeout",
            message="",
            provider="openai",
            model=MODEL,
            request_id="e1",
            retries_attempted=0,
        ),
    ])
    session = Session(MODEL)
    session.send("ok")
    session.send("fail")
    assert session.total_cost() == pytest.approx(0.05)
    assert len(session.history) == 2


def test_session_history_is_readonly(mocker):
    mocker.patch("llmcall.session._call", return_value=_ok_response())
    session = Session(MODEL)
    session.send("hi")
    history = session.history
    history.clear()
    assert len(session.history) == 2
