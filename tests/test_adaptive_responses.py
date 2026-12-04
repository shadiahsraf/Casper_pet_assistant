"""Unit tests for token-efficient adaptive prompts and runtime context wiring."""

from __future__ import annotations

import os
from datetime import datetime
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.brain.prompts import build_system_prompt
from app.config import DEFAULT_ASSETS_DIR, AppConfig
from app.ui.pet_window import AvatarState, PetWindow


def test_adaptive_prompt_token_efficiency_and_directives() -> None:
    prompt = build_system_prompt(
        default_language="en",
        energy=85,
        pet_state="idle",
        woke_from_sleep=False,
        tts_enabled=False,
        now=datetime(2026, 11, 25, 11, 0),
    )
    # Lightweight for free-tier token budgets
    assert len(prompt) < 1400
    assert "Egyptian Arabic" in prompt
    assert "Modern Standard Arabic" in prompt
    assert "daytime" in prompt
    assert "Output=text_only" in prompt


def test_adaptive_prompt_time_sleep_and_tts_modes() -> None:
    night_prompt = build_system_prompt(
        default_language="ar",
        energy=20,
        pet_state="idle",
        woke_from_sleep=True,
        tts_enabled=True,
        now=datetime(2026, 11, 25, 23, 30),
    )
    assert "FallbackLang=Arabic" in night_prompt
    assert "late_night" in night_prompt
    assert "JustWokeUp=true" in night_prompt
    assert "Energy=20/100 (hungry/tired)" in night_prompt
    assert "Output=TTS_voice" in night_prompt


def test_groq_client_injects_runtime_context() -> None:
    captured_system: list[str] = []

    class FakeCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            captured_system.append(messages[0]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="أهلاً!"))]
            )

    client = GroqClient(
        api_key="gsk_test",
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    reply = client.generate_reply(
        "إزيك يا كاسبر؟",
        energy=60,
        pet_state="idle",
        woke_from_sleep=True,
        tts_enabled=True,
    )
    assert reply == "أهلاً!"
    assert "JustWokeUp=true" in captured_system[0]
    assert "Output=TTS_voice" in captured_system[0]


def test_pet_window_passes_runtime_context_and_resets_woke_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(groq_api_key="gsk_test", assets_dir=DEFAULT_ASSETS_DIR, tts_enabled=True)
    win = PetWindow(cfg, GroqClient("gsk_test", client=object()))

    sent_calls: list[dict] = []
    monkeypatch.setattr(
        win.chat_widget,
        "send_to_groq",
        lambda text, energy, **kwargs: sent_calls.append({"text": text, "energy": energy, **kwargs}),
    )

    win.controller.set_state(AvatarState.SLEEPING)
    win._on_user_interacted()  # wakes Casper -> sets _just_woke_from_sleep = True
    assert win._just_woke_from_sleep is True

    win._on_message_submitted("Hello Casper")
    assert len(sent_calls) == 1
    assert sent_calls[0]["woke_from_sleep"] is True
    assert sent_calls[0]["tts_enabled"] is True
    assert win._just_woke_from_sleep is False

    win.close()
    assert app is not None
