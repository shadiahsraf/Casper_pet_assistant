"""Safety guardrails and input validators for Casper's built-in tools."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from urllib.parse import urlparse


class SafetyLevel(str, Enum):
    """Execution policy for a tool call."""

    DIRECT = "direct"
    CONFIRMATION_REQUIRED = "confirmation_required"


class GuardrailError(ValueError):
    """Raised when a tool argument violates Casper's safety guardrails."""


def validate_http_url(url: str) -> str:
    """Validate that a URL uses http or https and has a network host."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise GuardrailError("URL cannot be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise GuardrailError(
            f"Only http:// and https:// URLs are allowed, got {parsed.scheme or 'none'!r}."
        )
    if not parsed.netloc:
        raise GuardrailError("URL must include a valid domain/host.")
    return cleaned


def validate_allowed_app(app_name: str, allowed_apps: Sequence[str]) -> str:
    """Validate that app_name is in the configured allowlist."""
    normalized = (app_name or "").strip().lower()
    if not normalized:
        raise GuardrailError("Application name cannot be empty.")

    allowed_set = {item.strip().lower() for item in allowed_apps if item.strip()}
    if normalized not in allowed_set:
        raise GuardrailError(
            f"App '{normalized}' is not in CASPER_ALLOWED_APPS."
        )
    return normalized


def validate_note_text(text: str, max_length: int = 500) -> str:
    """Validate non-empty quick note text."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise GuardrailError("Note text cannot be empty.")
    if len(cleaned) > max_length:
        raise GuardrailError(f"Note text is too long (max {max_length} characters).")
    return cleaned
