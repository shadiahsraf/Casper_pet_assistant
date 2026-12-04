"""Unit tests for configuration, avatar state/energy/sleep, and Groq client."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from PIL import Image
from PyQt6.QtCore import QRect, QSize

from app.brain.groq_client import GroqClient, GroqClientError
from app.config import (
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_MODEL,
    ConfigError,
    detect_text_direction,
    is_rtl_language,
    load_config,
)
from app.ui.pet_window import (
    AVATAR_FILENAMES,
    LEFT_WALK_FILENAMES,
    RIGHT_WALK_FILENAMES,
    WALK_FRAME_FILENAMES,
    AvatarState,
    PetStateController,
    compute_chat_popup_position,
    compute_taskbar_position,
)
from app.ui.sprites import remove_magenta_background


def _clear_casper_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GROQ_FALLBACK_MODELS",
        "CASPER_LANGUAGE",
        "CASPER_WINDOW_X",
        "CASPER_WINDOW_Y",
        "CASPER_PET_SIZE",
        "CASPER_IDLE_SECONDS",
        "CASPER_INITIAL_ENERGY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_load_config_missing_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_casper_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("CASPER_LANGUAGE=en\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="GROQ_API_KEY is missing"):
        load_config(env_path=env_file, override=True)


def test_load_config_placeholder_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_casper_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=your_groq_api_key_here\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="GROQ_API_KEY is missing"):
        load_config(env_path=env_file, override=True)


def test_load_config_valid_defaults_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_casper_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GROQ_API_KEY=gsk_test_123",
                "CASPER_LANGUAGE=ar",
                "CASPER_WINDOW_X=250",
                "CASPER_WINDOW_Y=300",
                "CASPER_PET_SIZE=200",
                "CASPER_IDLE_SECONDS=90",
                "CASPER_INITIAL_ENERGY=70",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.groq_api_key == "gsk_test_123"
    assert cfg.groq_model == DEFAULT_MODEL
    assert cfg.groq_models == (DEFAULT_MODEL, *DEFAULT_FALLBACK_MODELS)
    assert cfg.default_language == "ar"
    assert cfg.is_rtl is True
    assert cfg.window_x == 250
    assert cfg.window_y == 300
    assert cfg.pet_size == 200
    assert cfg.idle_seconds == 90
    assert cfg.initial_energy == 70


def test_load_config_invalid_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_casper_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test\nCASPER_INITIAL_ENERGY=150\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="between 0 and 100"):
        load_config(env_path=env_file, override=True)


def test_language_and_direction_detection() -> None:
    assert is_rtl_language("ar") is True
    assert is_rtl_language("en") is False
    assert detect_text_direction("مرحبا كاسبر", fallback_language="en") == "rtl"
    assert detect_text_direction("Hello Casper", fallback_language="ar") == "ltr"
    assert detect_text_direction("12345", fallback_language="ar") == "rtl"


def test_avatar_state_filenames_complete() -> None:
    for state in AvatarState:
        assert state in AVATAR_FILENAMES
        assert AVATAR_FILENAMES[state].endswith(".png")


def test_pet_state_controller_energy_feed_and_sleep() -> None:
    now = [100.0]
    ctrl = PetStateController(initial_energy=80, idle_seconds=60, clock=lambda: now[0])

    assert ctrl.state == AvatarState.IDLE
    assert ctrl.consume_energy(10) == 70

    now[0] += 61.0
    assert ctrl.check_idle() == AvatarState.SLEEPING

    assert ctrl.record_activity() == AvatarState.IDLE

    assert ctrl.feed_dry_food(boost=50) == AvatarState.EATING
    assert ctrl.energy == 100


def _fake_groq_response(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_groq_client_with_mock() -> None:
    class FakeCompletions:
        def create(self, model, messages, temperature):
            assert model == DEFAULT_MODEL
            assert "Casper" in messages[0]["content"]
            return _fake_groq_response("Meow! Hello there.")

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = GroqClient(api_key="dummy", client=fake_sdk)

    reply = client.generate_reply("Hi Casper!", energy=90)
    assert reply == "Meow! Hello there."
    assert len(client.history) == 2

    with pytest.raises(GroqClientError):
        client.generate_reply("   ")


def test_load_config_fallback_models_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_casper_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GROQ_API_KEY=gsk_test_123",
                "GROQ_MODEL=llama-3.3-70b-versatile",
                "GROQ_FALLBACK_MODELS=llama-3.1-8b-instant, llama-3.3-70b-versatile, llama-3.1-8b-instant",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.groq_models == (
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    )


def test_groq_client_fallback_on_503_and_429() -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    class FakeCompletions:
        def create(self, model, messages, temperature):
            calls.append(model)
            if model == "llama-3.3-70b-versatile":
                raise RuntimeError("503 Service Unavailable")
            if model == "llama-3.1-8b-instant":
                raise RuntimeError("429 rate_limit_exceeded")
            return _fake_groq_response("Purr! Fallback model worked.")

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = GroqClient(
        api_key="dummy",
        model="llama-3.3-70b-versatile",
        fallback_models=["llama-3.1-8b-instant", "gemma2-9b-it"],
        sleep_fn=sleeps.append,
        client=fake_sdk,
    )

    reply = client.generate_reply("Hello Casper")
    assert reply == "Purr! Fallback model worked."
    assert calls == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]
    assert sleeps == [0.5, 0.5]
    assert len(client.history) == 2


def test_groq_client_auth_error_fails_immediately() -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    class FakeCompletions:
        def create(self, model, messages, temperature):
            calls.append(model)
            raise RuntimeError("401 Unauthorized: invalid_api_key")

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = GroqClient(
        api_key="bad-key",
        model="llama-3.3-70b-versatile",
        fallback_models=["llama-3.1-8b-instant"],
        sleep_fn=sleeps.append,
        client=fake_sdk,
    )

    with pytest.raises(GroqClientError, match="401/403"):
        client.generate_reply("Hello")

    assert calls == ["llama-3.3-70b-versatile"]
    assert sleeps == []


def test_groq_client_all_models_fail_raises_friendly_error() -> None:
    calls: list[str] = []

    class FakeCompletions:
        def create(self, model, messages, temperature):
            calls.append(model)
            raise RuntimeError("503 Service Unavailable")

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = GroqClient(
        api_key="dummy",
        model="llama-3.3-70b-versatile",
        fallback_models=["llama-3.1-8b-instant"],
        sleep_fn=lambda _: None,
        client=fake_sdk,
    )

    with pytest.raises(GroqClientError, match="catnap"):
        client.generate_reply("Hello")

    assert calls == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]


def test_default_pet_size_96_and_idle_20(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_casper_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.pet_size == 96
    assert cfg.idle_seconds == 20


def test_walking_directional_4_frame_cycling_and_20s_sleep() -> None:
    assert LEFT_WALK_FILENAMES == ("walk_1.png", "walk_2.png", "walk_3.png", "walk_4.png")
    assert RIGHT_WALK_FILENAMES == ("walk_5.png", "walk_6.png", "walk_7.png", "walk_8.png")
    assert len(WALK_FRAME_FILENAMES) == 8
    now = [100.0]
    ctrl = PetStateController(initial_energy=85, idle_seconds=20, clock=lambda: now[0])

    ctrl.set_state(AvatarState.WALKING)
    frames = [ctrl.advance_walk_frame() for _ in range(6)]
    assert frames == [1, 2, 3, 0, 1, 2]

    # At 19s still walking; at 20s transitions to SLEEPING
    now[0] += 19.0
    assert ctrl.check_idle() == AvatarState.WALKING
    now[0] += 1.0
    assert ctrl.check_idle() == AvatarState.SLEEPING

    # Interaction wakes Casper up immediately
    assert ctrl.record_activity() == AvatarState.IDLE


def test_taskbar_and_chat_popup_bounds() -> None:
    available = QRect(0, 0, 1920, 1040)

    pos_mid = compute_taskbar_position(available, pet_width=56, pet_height=56, preferred_x=None)
    assert pos_mid.x() == (1920 - 56) // 2
    assert pos_mid.y() == available.bottom() - 56 + 1

    pos_right = compute_taskbar_position(available, pet_width=56, pet_height=56, preferred_x=5000)
    assert pos_right.x() == available.right() - 56 + 1
    assert pos_right.y() == available.bottom() - 56 + 1

    pos_left = compute_taskbar_position(available, pet_width=56, pet_height=56, preferred_x=-100)
    assert pos_left.x() == available.left()
    assert pos_left.y() == available.bottom() - 56 + 1

    pet_geo = QRect(pos_right.x(), pos_right.y(), 56, 56)
    popup_pos = compute_chat_popup_position(available, pet_geo, QSize(310, 260))
    assert popup_pos.x() >= available.left()
    assert popup_pos.x() + 310 <= available.right() + 1
    assert popup_pos.y() < pet_geo.top()
    assert popup_pos.y() >= available.top()


def test_remove_magenta_background_and_trim() -> None:
    # 10x10 near-magenta image with a 4x4 orange cat square in the center
    img = Image.new("RGBA", (10, 10), (235, 20, 232, 255))
    for y in range(3, 7):
        for x in range(3, 7):
            img.putpixel((x, y), (244, 162, 97, 255))

    cleaned = remove_magenta_background(img)
    assert cleaned.mode == "RGBA"
    assert cleaned.size == (4, 4)
    assert cleaned.getpixel((1, 1)) == (244, 162, 97, 255)
