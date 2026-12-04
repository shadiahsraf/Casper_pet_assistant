"""Fast, free-tier text translation tool using Groq primary with Gemini fallback."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

VALID_STYLES = ("natural", "academic", "technical")
_STYLE_GUIDANCE: dict[str, str] = {
    "natural": "Use natural, fluent everyday phrasing while preserving meaning and formatting.",
    "academic": "Use formal, scholarly phrasing with precise terminology and clear structure.",
    "technical": "Use accurate technical phrasing, preserving code/technical identifiers and formatting.",
}


def _try_gemini_fallback(
    system_prompt: str,
    user_prompt: str,
    gemini_client: Any | None = None,
) -> str | None:
    """Attempt translation via Gemini if a client or GEMINI_API_KEY is available."""
    client = gemini_client
    if client is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        try:
            from app.brain.gemini_client import GeminiClient

            client = GeminiClient(api_key=api_key)
        except Exception as exc:
            logger.warning("Could not initialize Gemini fallback client: %s", exc)
            return None

    try:
        if hasattr(client, "generate_reply"):
            return str(client.generate_reply(f"{system_prompt}\n\n{user_prompt}")).strip()
    except Exception as exc:
        logger.warning("Gemini translation fallback failed: %s", exc)
    return None


def translate_text(
    text: str,
    target_language: str,
    style: str = "natural",
    *,
    groq_client: Any | None = None,
    gemini_client: Any | None = None,
) -> str:
    """Translate text into target_language using natural, academic, or technical style."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        return "Please provide some text to translate!"

    cleaned_target = (target_language or "").strip()
    if not cleaned_target:
        return "Please specify the target language for translation."

    normalized_style = (style or "natural").strip().lower()
    if normalized_style not in VALID_STYLES:
        normalized_style = "natural"

    system_prompt = (
        f"You are a precise translator. Translate the user's text into {cleaned_target}. "
        f"{_STYLE_GUIDANCE[normalized_style]} "
        "Preserve line breaks and technical terms. Output only the translated text."
    )

    if groq_client is not None:
        try:
            if hasattr(groq_client, "complete_stateless"):
                return str(groq_client.complete_stateless(system_prompt, cleaned_text)).strip()
            return str(groq_client.generate_reply(f"{system_prompt}\n\n{cleaned_text}")).strip()
        except Exception as exc:
            logger.warning("Groq translation failed (%s); trying Gemini fallback.", exc)

    gemini_result = _try_gemini_fallback(system_prompt, cleaned_text, gemini_client=gemini_client)
    if gemini_result:
        return gemini_result

    return "Meow... I couldn't translate that right now. Please try again in a moment!"
