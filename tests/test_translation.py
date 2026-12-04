"""Unit tests for Casper's free-tier text translation tool."""

from __future__ import annotations

import json
from types import SimpleNamespace

from app.brain.groq_client import GroqClient
from app.config import AppConfig
from app.tools.guardrails import SafetyLevel
from app.tools.registry import build_default_registry
from app.tools.translation_tool import VALID_STYLES, translate_text


def test_translate_text_empty_input_skips_api() -> None:
    calls: list[str] = []

    class FakeClient:
        def complete_stateless(self, sys_p, user_p):
            calls.append(user_p)
            return "should not run"

    assert "provide some text" in translate_text("   ", "Arabic", groq_client=FakeClient()).lower()
    assert calls == []
    assert "target language" in translate_text("Hello", "", groq_client=FakeClient()).lower()


def test_translate_text_styles_and_languages() -> None:
    prompts_seen: list[tuple[str, str]] = []

    class FakeGroq:
        def complete_stateless(self, sys_p: str, user_p: str) -> str:
            prompts_seen.append((sys_p, user_p))
            if "Arabic" in sys_p:
                return "مرحباً بالعالم"
            return "Translated technical output"

    fake = FakeGroq()
    res_nat = translate_text("Hello world", "Arabic", style="natural", groq_client=fake)
    assert res_nat == "مرحباً بالعالم"
    assert "natural" in prompts_seen[-1][0].lower()

    res_acad = translate_text("The hypothesis holds.", "English", style="academic", groq_client=fake)
    assert res_acad == "Translated technical output"
    assert "scholarly" in prompts_seen[-1][0].lower()

    res_tech = translate_text("Run `pytest -v`", "English", style="technical", groq_client=fake)
    assert res_tech == "Translated technical output"
    assert "technical" in prompts_seen[-1][0].lower()
    assert VALID_STYLES == ("natural", "academic", "technical")


def test_translate_text_fallback_to_gemini_and_all_fail() -> None:
    class FailingGroq:
        def complete_stateless(self, _sys_p, _user_p):
            raise RuntimeError("429 rate limit")

    class WorkingGemini:
        def generate_reply(self, prompt: str) -> str:
            assert "French" in prompt
            return "Bonjour le monde"

    res = translate_text(
        "Hello world",
        "French",
        groq_client=FailingGroq(),
        gemini_client=WorkingGemini(),
    )
    assert res == "Bonjour le monde"

    class FailingGemini:
        def generate_reply(self, _prompt: str) -> str:
            raise RuntimeError("503 unavailable")

    err_res = translate_text(
        "Hello world",
        "French",
        groq_client=FailingGroq(),
        gemini_client=FailingGemini(),
    )
    assert "couldn't translate" in err_res.lower()


def test_translate_text_registered_as_direct_tool() -> None:
    cfg = AppConfig(groq_api_key="gsk_test")
    calls = [0]

    class FakeCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            calls[0] += 1
            if calls[0] == 1 and _kwargs.get("tools"):
                tc = SimpleNamespace(
                    id="c_tr",
                    function=SimpleNamespace(
                        name="translate_text",
                        arguments=json.dumps(
                            {
                                "text": "Good morning",
                                "target_language": "Arabic",
                                "style": "natural",
                            }
                        ),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            if messages[0]["role"] == "system" and "translator" in messages[0]["content"].lower():
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="صباح الخير"))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Here is the translation: صباح الخير"))]
            )

    client = GroqClient(
        api_key="gsk_test",
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    registry = build_default_registry(cfg, ai_client=client)
    client.tool_registry = registry

    assert registry.get("translate_text").safety_level == SafetyLevel.DIRECT
    turn = client.generate_turn("Translate 'Good morning' to Arabic")
    assert turn.pending_confirmation is None
    assert "صباح الخير" in (turn.reply_text or "")
