"""Gemini API client wrapper for Casper with automatic multi-model fallback."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from app.brain.prompts import build_system_prompt
from app.config import DEFAULT_FALLBACK_MODELS, DEFAULT_MODEL

logger = logging.getLogger(__name__)

_AUTH_ERROR_CODES = {401, 403}
_AUTH_ERROR_MARKERS = (
    "401",
    "403",
    "unauthenticated",
    "permission_denied",
    "api_key_invalid",
    "invalid api key",
)
_TRANSIENT_ERROR_CODES = {429, 500, 503, 504}
_TRANSIENT_ERROR_MARKERS = (
    "429",
    "500",
    "503",
    "504",
    "unavailable",
    "resource_exhausted",
    "rate limit",
    "quota",
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
)


class GeminiClientError(RuntimeError):
    """Raised when a Gemini API request fails."""


@dataclass
class ChatTurn:
    """A single turn in Casper's short-term conversation history."""

    role: str  # "user" or "model"
    text: str


def _extract_status_code(exc: Exception) -> int | None:
    """Extract an HTTP status code from a Gemini/HTTP exception if present."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_auth_error(exc: Exception) -> bool:
    """Return True for authentication or permission errors (401/403)."""
    code = _extract_status_code(exc)
    if code in _AUTH_ERROR_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _AUTH_ERROR_MARKERS)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for rate-limit, availability, or temporary network/timeout errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    code = _extract_status_code(exc)
    if code in _TRANSIENT_ERROR_CODES:
        return True
    cls_name = type(exc).__name__.lower()
    if "timeout" in cls_name or "connect" in cls_name:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)


def _dedupe_models(primary: str, fallbacks: Sequence[str] | None) -> tuple[str, ...]:
    """Return a deduplicated ordered tuple of models starting with primary."""
    candidates = [primary]
    if fallbacks is None:
        candidates.extend(DEFAULT_FALLBACK_MODELS)
    else:
        candidates.extend(fallbacks)

    seen: set[str] = set()
    ordered: list[str] = []
    for name in candidates:
        cleaned = name.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return tuple(ordered)


class GeminiClient:
    """Thin, stateful wrapper around google.genai.Client with multi-model fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        fallback_models: Sequence[str] | None = None,
        default_language: str = "en",
        max_history_turns: int = 20,
        backoff_seconds: float = 0.5,
        request_timeout_ms: int = 12_000,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.models = _dedupe_models(model, fallback_models)
        self.default_language = default_language
        self.max_history_turns = max_history_turns
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep_fn
        if client is not None:
            self._client = client
        else:
            http_options = types.HttpOptions(
                timeout=request_timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=api_key, http_options=http_options)
        self._history: list[ChatTurn] = []

    @property
    def history(self) -> list[ChatTurn]:
        """Return a shallow copy of the conversation history."""
        return list(self._history)

    def clear_history(self) -> None:
        """Reset conversation history."""
        self._history.clear()

    def generate_reply(
        self,
        user_message: str,
        energy: int | None = None,
        *,
        pet_state: str | None = None,
        woke_from_sleep: bool = False,
        tts_enabled: bool = False,
    ) -> str:
        """Send a user message to Gemini, falling back across models on transient errors."""
        cleaned = user_message.strip()
        if not cleaned:
            raise GeminiClientError("Meow? Try typing a message first!")

        system_instruction = build_system_prompt(
            default_language=self.default_language,
            energy=energy,
            pet_state=pet_state,
            woke_from_sleep=woke_from_sleep,
            tts_enabled=tts_enabled,
        )

        contents = [
            types.Content(
                role=turn.role,
                parts=[types.Part.from_text(text=turn.text)],
            )
            for turn in self._history[-self.max_history_turns :]
        ]
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=cleaned)],
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.7,
        )

        last_exc: Exception | None = None
        for idx, candidate_model in enumerate(self.models):
            try:
                response = self._client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if _is_auth_error(exc):
                    logger.error(
                        "Gemini authentication/permission error on model %s: %s",
                        candidate_model,
                        exc,
                        exc_info=exc,
                    )
                    raise GeminiClientError(
                        "Meow! My Gemini API key was rejected (401/403). "
                        "Please check GEMINI_API_KEY in .env."
                    ) from exc

                has_next = idx + 1 < len(self.models)
                if _is_transient_error(exc) and has_next:
                    logger.warning(
                        "Model %s failed with transient error (%s); "
                        "backing off %.1fs and falling back to %s.",
                        candidate_model,
                        exc,
                        self.backoff_seconds,
                        self.models[idx + 1],
                    )
                    self._sleep(self.backoff_seconds)
                    continue

                if has_next:
                    logger.warning(
                        "Model %s failed (%s); trying next fallback model %s.",
                        candidate_model,
                        exc,
                        self.models[idx + 1],
                    )
                    self._sleep(self.backoff_seconds)
                    continue

                break

            reply_text = (getattr(response, "text", None) or "").strip()
            if not reply_text:
                last_exc = GeminiClientError(
                    f"Model {candidate_model} returned an empty response."
                )
                if idx + 1 < len(self.models):
                    logger.warning(
                        "Model %s returned an empty response; falling back to %s.",
                        candidate_model,
                        self.models[idx + 1],
                    )
                    self._sleep(self.backoff_seconds)
                    continue
                break

            logger.info("Gemini reply succeeded using model: %s", candidate_model)
            self._history.append(ChatTurn(role="user", text=cleaned))
            self._history.append(ChatTurn(role="model", text=reply_text))
            if len(self._history) > self.max_history_turns * 2:
                self._history = self._history[-self.max_history_turns * 2 :]
            return reply_text

        logger.error(
            "All configured Gemini models failed (%s). Last error: %s",
            ", ".join(self.models),
            last_exc,
            exc_info=last_exc,
        )
        raise GeminiClientError(
            "Meow... my brain is taking a quick catnap right now. "
            "Please try again in a moment!"
        ) from last_exc
