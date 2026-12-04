"""Groq API client wrapper for Casper with multi-model fallback and safe tool calling."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from groq import Groq

from app.brain.prompts import build_system_prompt
from app.config import DEFAULT_FALLBACK_MODELS, DEFAULT_MODEL
from app.tools.guardrails import GuardrailError, SafetyLevel
from app.tools.registry import ToolCallRequest, ToolRegistry

logger = logging.getLogger(__name__)

_AUTH_ERROR_CODES = {401, 403}
_AUTH_ERROR_MARKERS = (
    "401",
    "403",
    "unauthorized",
    "invalid_api_key",
    "invalid api key",
    "authentication",
    "permission",
)
_TRANSIENT_ERROR_CODES = {429, 500, 503, 504}
_TRANSIENT_ERROR_MARKERS = (
    "429",
    "500",
    "503",
    "504",
    "unavailable",
    "rate_limit",
    "rate limit",
    "quota",
    "timeout",
    "timed out",
    "connection",
    "overloaded",
)


class GroqClientError(RuntimeError):
    """Raised when a Groq API request fails."""


@dataclass
class ChatTurn:
    """A single turn in Casper's short-term conversation history."""

    role: str  # "user" or "assistant"
    text: str


@dataclass(frozen=True)
class PendingToolConfirmation:
    """State needed to resume a turn after user confirms or cancels a tool."""

    user_message: str
    model: str
    messages: list[dict[str, Any]]
    tool_request: ToolCallRequest


@dataclass(frozen=True)
class BrainTurnResult:
    """Result of a brain turn: either a reply string or a pending tool confirmation."""

    reply_text: str | None = None
    pending_confirmation: PendingToolConfirmation | None = None


def _extract_status_code(exc: Exception) -> int | None:
    """Extract an HTTP status code from a Groq/HTTP exception if present."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_auth_error(exc: Exception) -> bool:
    """Return True for authentication or permission errors (401/403)."""
    if _extract_status_code(exc) in _AUTH_ERROR_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _AUTH_ERROR_MARKERS)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for rate-limit, availability, or temporary network/timeout errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if _extract_status_code(exc) in _TRANSIENT_ERROR_CODES:
        return True
    cls_name = type(exc).__name__.lower()
    if "timeout" in cls_name or "connect" in cls_name or "ratelimit" in cls_name:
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


class GroqClient:
    """Thin, stateful wrapper around groq.Groq with multi-model fallback and tools."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        fallback_models: Sequence[str] | None = None,
        default_language: str = "en",
        max_history_turns: int = 20,
        backoff_seconds: float = 0.5,
        request_timeout_seconds: float = 12.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        tool_registry: ToolRegistry | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.models = _dedupe_models(model, fallback_models)
        self.default_language = default_language
        self.max_history_turns = max_history_turns
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep_fn
        self.tool_registry = tool_registry
        self._client = (
            client
            if client is not None
            else Groq(api_key=api_key, timeout=request_timeout_seconds, max_retries=0)
        )
        self._history: list[ChatTurn] = []

    @property
    def history(self) -> list[ChatTurn]:
        """Return a shallow copy of the conversation history."""
        return list(self._history)

    def clear_history(self) -> None:
        """Reset conversation history."""
        self._history.clear()

    def _record_turn(self, user_message: str, reply_text: str) -> None:
        self._history.append(ChatTurn(role="user", text=user_message))
        self._history.append(ChatTurn(role="assistant", text=reply_text))
        if len(self._history) > self.max_history_turns * 2:
            self._history = self._history[-self.max_history_turns * 2 :]

    def _create_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.7,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return self._client.chat.completions.create(**kwargs)

    def _call_with_fallback(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[str, Any]:
        last_exc: Exception | None = None
        for idx, candidate_model in enumerate(self.models):
            try:
                response = self._create_completion(candidate_model, messages, tools=tools)
                return candidate_model, response
            except Exception as exc:
                last_exc = exc
                if _is_auth_error(exc):
                    logger.error(
                        "Groq authentication/permission error on model %s: %s",
                        candidate_model,
                        exc,
                        exc_info=exc,
                    )
                    raise GroqClientError(
                        "Meow! My Groq API key was rejected (401/403). "
                        "Please check GROQ_API_KEY in .env."
                    ) from exc

                # If tool calling failed with a 400/tool error, retry plain text on same model
                if tools and "tool" in str(exc).lower() and _extract_status_code(exc) == 400:
                    logger.warning(
                        "Model %s rejected tool schema (%s); retrying plain text.",
                        candidate_model,
                        exc,
                    )
                    try:
                        response = self._create_completion(candidate_model, messages, tools=None)
                        return candidate_model, response
                    except Exception as plain_exc:
                        last_exc = plain_exc

                has_next = idx + 1 < len(self.models)
                if has_next:
                    reason = "transient error" if _is_transient_error(last_exc) else "error"
                    logger.warning(
                        "Model %s failed with %s (%s); backing off %.1fs and falling back to %s.",
                        candidate_model,
                        reason,
                        last_exc,
                        self.backoff_seconds,
                        self.models[idx + 1],
                    )
                    self._sleep(self.backoff_seconds)
                    continue
                break

        logger.error(
            "All configured Groq models failed (%s). Last error: %s",
            ", ".join(self.models),
            last_exc,
            exc_info=last_exc,
        )
        raise GroqClientError(
            "Meow... my brain is taking a quick catnap right now. "
            "Please try again in a moment!"
        ) from last_exc

    def generate_turn(
        self,
        user_message: str,
        energy: int | None = None,
        *,
        pet_state: str | None = None,
        woke_from_sleep: bool = False,
        tts_enabled: bool = False,
    ) -> BrainTurnResult:
        """Send a user message to Groq, handling direct tools and confirmation-required tools."""
        cleaned = user_message.strip()
        if not cleaned:
            raise GroqClientError("Meow? Try typing a message first!")

        system_instruction = build_system_prompt(
            default_language=self.default_language,
            energy=energy,
            pet_state=pet_state,
            woke_from_sleep=woke_from_sleep,
            tts_enabled=tts_enabled,
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}]
        for turn in self._history[-self.max_history_turns :]:
            messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": cleaned})

        tools = self.tool_registry.get_openai_schemas() if self.tool_registry is not None else None
        used_model, response = self._call_with_fallback(messages, tools=tools)

        choices = getattr(response, "choices", None) or []
        message_obj = choices[0].message if choices else None
        tool_calls = getattr(message_obj, "tool_calls", None) or []

        if tool_calls and self.tool_registry is not None:
            tc = tool_calls[0]
            call_id = getattr(tc, "id", "call_1")
            fn = getattr(tc, "function", None)
            tool_name = getattr(fn, "name", "")
            raw_args = getattr(fn, "arguments", "{}") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}

            assistant_msg = {
                "role": "assistant",
                "content": getattr(message_obj, "content", None) or "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": raw_args},
                    }
                ],
            }
            messages_with_call = [*messages, assistant_msg]

            try:
                tool_req = self.tool_registry.inspect_call(call_id, tool_name, parsed_args)
            except GuardrailError as exc:
                tool_output = f"Blocked by safety guardrail: {exc}"
                messages_with_call.append(
                    {"role": "tool", "tool_call_id": call_id, "content": tool_output}
                )
                _, follow_resp = self._call_with_fallback(messages_with_call, tools=None)
                reply = self._extract_text(follow_resp)
                self._record_turn(cleaned, reply)
                return BrainTurnResult(reply_text=reply)

            if tool_req.safety_level == SafetyLevel.CONFIRMATION_REQUIRED:
                return BrainTurnResult(
                    pending_confirmation=PendingToolConfirmation(
                        user_message=cleaned,
                        model=used_model,
                        messages=messages_with_call,
                        tool_request=tool_req,
                    )
                )

            # Direct safe tool: execute immediately and summarize
            try:
                tool_output = self.tool_registry.execute(tool_req.name, tool_req.arguments)
            except GuardrailError as exc:
                tool_output = f"Blocked by safety guardrail: {exc}"

            messages_with_call.append(
                {"role": "tool", "tool_call_id": call_id, "content": tool_output}
            )
            _, follow_resp = self._call_with_fallback(messages_with_call, tools=None)
            reply = self._extract_text(follow_resp)
            logger.info("Groq tool+reply succeeded using model: %s", used_model)
            self._record_turn(cleaned, reply)
            return BrainTurnResult(reply_text=reply)

        reply_text = self._extract_text(response)
        logger.info("Groq reply succeeded using model: %s", used_model)
        self._record_turn(cleaned, reply_text)
        return BrainTurnResult(reply_text=reply_text)

    def execute_confirmed_tool(self, pending: PendingToolConfirmation) -> str:
        """Execute a user-confirmed tool and return Casper's natural follow-up reply."""
        if self.tool_registry is None:
            raise GroqClientError("Tool registry is not configured.")

        try:
            tool_output = self.tool_registry.execute(
                pending.tool_request.name,
                pending.tool_request.arguments,
            )
        except GuardrailError as exc:
            tool_output = f"Blocked by safety guardrail: {exc}"

        updated_messages = [
            *pending.messages,
            {
                "role": "tool",
                "tool_call_id": pending.tool_request.call_id,
                "content": tool_output,
            },
        ]
        try:
            _, follow_resp = self._call_with_fallback(updated_messages, tools=None)
            reply = self._extract_text(follow_resp)
        except GroqClientError:
            reply = tool_output

        self._record_turn(pending.user_message, reply)
        return reply

    def generate_reply(
        self,
        user_message: str,
        energy: int | None = None,
        *,
        pet_state: str | None = None,
        woke_from_sleep: bool = False,
        tts_enabled: bool = False,
    ) -> str:
        """Convenience wrapper returning plain reply text (raises if confirmation needed)."""
        result = self.generate_turn(
            user_message,
            energy=energy,
            pet_state=pet_state,
            woke_from_sleep=woke_from_sleep,
            tts_enabled=tts_enabled,
        )
        if result.reply_text is not None:
            return result.reply_text
        raise GroqClientError("This action requires user confirmation.")

    def complete_stateless(self, system_prompt: str, user_prompt: str) -> str:
        """Run a one-shot completion without mutating chat history or invoking tools."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        _, response = self._call_with_fallback(messages, tools=None)
        return self._extract_text(response)

    @staticmethod
    def _extract_text(response: Any) -> str:
        choices = getattr(response, "choices", None) or []
        reply_text = (
            (getattr(choices[0].message, "content", None) or "").strip()
            if choices
            else ""
        )
        if not reply_text:
            raise GroqClientError("Groq returned an empty response.")
        return reply_text
