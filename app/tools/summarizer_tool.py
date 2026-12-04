"""Safe text summarization and .txt/.md file-saving tool for Casper."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from app.tools.guardrails import GuardrailError

logger = logging.getLogger(__name__)

ALLOWED_SUMMARY_EXTENSIONS = (".txt", ".md")
VALID_SUMMARY_STYLES = ("bullets", "paragraph", "concise")
_UNSAFE_NAME_CHARS_RE = re.compile(r"[^A-Za-z0-9\u0600-\u06FF._ -]+")
_BLOCKED_PATH_MARKERS = (
    "\\windows\\",
    "/windows/",
    "\\windows",
    "/windows",
    "\\program files",
    "/program files",
    "\\programdata",
    "/programdata",
    "\\system32",
    "/system32",
)


def _validate_target_path(target: Path) -> Path:
    """Ensure target is a safe .txt or .md path and not a system/config file."""
    if target.suffix == "":
        target = target.with_suffix(".txt")

    ext = target.suffix.lower()
    if ext not in ALLOWED_SUMMARY_EXTENSIONS:
        raise GuardrailError(
            f"Only .txt and .md files are allowed for summaries, got {ext!r}."
        )

    if target.name.lower().startswith(".env"):
        raise GuardrailError("Writing to .env files is not allowed.")

    resolved = target.resolve()
    lowered = str(resolved).lower()
    for marker in _BLOCKED_PATH_MARKERS:
        if marker in lowered:
            raise GuardrailError(f"Writing to system directory '{resolved}' is not allowed.")

    return resolved


def resolve_summary_path(
    summaries_dir: Path,
    output_path: str | None = None,
    filename: str | None = None,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[Path, bool]:
    """Resolve destination path and whether user confirmation is required.

    Returns:
        (resolved_path, requires_confirmation)
    """
    base_dir = summaries_dir.resolve()
    raw_out = (output_path or "").strip()

    if raw_out:
        candidate = Path(raw_out).expanduser()
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        resolved = _validate_target_path(candidate)
        is_outside = not resolved.is_relative_to(base_dir)
        return resolved, (is_outside or resolved.exists())

    raw_name = (filename or "").strip()
    if raw_name:
        leaf = Path(raw_name).name
        sanitized = _UNSAFE_NAME_CHARS_RE.sub("_", leaf).strip(" .")
        if not sanitized:
            sanitized = f"summary_{now_fn().strftime('%Y%m%d_%H%M%S')}.txt"
        resolved = _validate_target_path(base_dir / sanitized)
    else:
        default_name = f"summary_{now_fn().strftime('%Y%m%d_%H%M%S')}.txt"
        resolved = _validate_target_path(base_dir / default_name)

    return resolved, resolved.exists()


def summarize_text(
    content: str,
    style: str = "bullets",
    *,
    groq_client: Any | None = None,
    gemini_client: Any | None = None,
) -> str:
    """Summarize content in its original language using Groq primary with Gemini fallback."""
    cleaned = (content or "").strip()
    if not cleaned:
        raise GuardrailError("Cannot summarize empty text.")

    norm_style = (style or "bullets").strip().lower()
    if norm_style not in VALID_SUMMARY_STYLES:
        norm_style = "bullets"

    style_note = {
        "bullets": "Format the summary as clear, concise bullet points.",
        "paragraph": "Format the summary as a clear, well-structured paragraph.",
        "concise": "Keep the summary ultra-concise (2-4 short sentences).",
    }[norm_style]

    system_prompt = (
        "You are a helpful summarizer. Summarize the user's text clearly in its "
        f"original language (Arabic or English). {style_note} "
        "Output only the summary."
    )

    if groq_client is not None:
        try:
            if hasattr(groq_client, "complete_stateless"):
                return str(groq_client.complete_stateless(system_prompt, cleaned)).strip()
            return str(groq_client.generate_reply(f"{system_prompt}\n\n{cleaned}")).strip()
        except Exception as exc:
            logger.warning("Groq summarization failed (%s); trying Gemini fallback.", exc)

    client = gemini_client
    if client is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                from app.brain.gemini_client import GeminiClient

                client = GeminiClient(api_key=api_key)
            except Exception as exc:
                logger.warning("Could not initialize Gemini fallback: %s", exc)

    if client is not None and hasattr(client, "generate_reply"):
        try:
            return str(client.generate_reply(f"{system_prompt}\n\n{cleaned}")).strip()
        except Exception as exc:
            logger.warning("Gemini summarization fallback failed: %s", exc)

    raise GuardrailError("Could not summarize the text right now—please try again in a moment.")


def summarize_and_save(
    content: str,
    summaries_dir: Path,
    output_path: str | None = None,
    filename: str | None = None,
    style: str = "bullets",
    *,
    groq_client: Any | None = None,
    gemini_client: Any | None = None,
    now_fn: Callable[[], datetime] = datetime.now,
) -> str:
    """Summarize content and save it as UTF-8 .txt/.md, returning path and preview."""
    target, _ = resolve_summary_path(
        summaries_dir=summaries_dir,
        output_path=output_path,
        filename=filename,
        now_fn=now_fn,
    )
    summary = summarize_text(
        content=content,
        style=style,
        groq_client=groq_client,
        gemini_client=gemini_client,
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(summary, encoding="utf-8")

    preview = summary if len(summary) <= 240 else summary[:237] + "..."
    return f"Saved summary to: {target}\n\nPreview:\n{preview}"
