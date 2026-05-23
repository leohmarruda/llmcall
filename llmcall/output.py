"""
llmcall.output — save_output() helper.
Saves LLMResponse to JSON, Markdown, or PDF.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Literal

from .models import LLMResponse, LLMError

_SUPPORTED = {"json", "md", "pdf"}
_EXT_MAP = {".json": "json", ".md": "md", ".markdown": "md", ".pdf": "pdf"}


def save_output(
    response: LLMResponse,
    path: str | Path,
    format: Literal["auto", "json", "md", "pdf"] = "auto",
) -> Path:
    """
    Save an LLMResponse to disk.

    Args:
        response: Must be LLMResponse. LLMError raises TypeError.
        path: Target file path.
        format: "auto" infers from extension; raises ValueError for unknown extensions.

    Returns:
        Resolved Path to the written file.
    """
    if isinstance(response, LLMError):
        raise TypeError(
            "save_output() requires an LLMResponse, not LLMError. "
            "Check for errors before saving."
        )
    if not isinstance(response, LLMResponse):
        raise TypeError(f"Expected LLMResponse, got {type(response).__name__}")

    p = Path(path)
    resolved_format = _resolve_format(p, format)

    p.parent.mkdir(parents=True, exist_ok=True)

    if resolved_format == "json":
        _write_json(response, p)
    elif resolved_format == "md":
        _write_md(response, p)
    elif resolved_format == "pdf":
        _write_pdf(response, p)

    return p


# ── Format writers ────────────────────────────────────────────────────────────

def _write_json(response: LLMResponse, path: Path) -> None:
    data = response.model_dump(exclude={"raw"})
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_md(response: LLMResponse, path: Path) -> None:
    path.write_text(response.content, encoding="utf-8")


def _write_pdf(response: LLMResponse, path: Path) -> None:
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise ImportError(
            "fpdf2 is required for PDF output. Install with: pip install fpdf2"
        ) from exc

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    effective_width = pdf.epw
    for line in response.content.splitlines():
        pdf.multi_cell(effective_width, 6, line or " ", new_x="LMARGIN", new_y="NEXT")

    pdf.output(str(path))


# ── Format resolution ─────────────────────────────────────────────────────────

def _resolve_format(path: Path, format: str) -> str:
    if format != "auto":
        if format not in _SUPPORTED:
            raise ValueError(f"Unsupported format '{format}'. Choose from: {_SUPPORTED}")
        return format

    ext = path.suffix.lower()
    if ext not in _EXT_MAP:
        raise ValueError(
            f"Cannot infer format from extension '{ext}'. "
            f"Supported: {list(_EXT_MAP.keys())}. Pass format= explicitly."
        )
    return _EXT_MAP[ext]
