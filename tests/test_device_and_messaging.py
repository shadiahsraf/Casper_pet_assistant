"""Unit tests for device volume/brightness controls and confirmation-gated WhatsApp/Email tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.config import AppConfig, ConfigError, load_config
from app.tools.device_controls import set_brightness, set_volume
from app.tools.guardrails import GuardrailError, SafetyLevel
from app.tools.messaging_tools import (
    build_whatsapp_send_uri,
    send_email,
    send_whatsapp_message,
    validate_email_address,
)
from app.tools.registry import build_default_registry
from app.ui.chat_widget import ChatWidget


def test_smtp_and_min_brightness_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "GROQ_API_KEY",
        "CASPER_MIN_BRIGHTNESS",
        "CASPER_SMTP_HOST",
        "CASPER_SMTP_PORT",
        "CASPER_SMTP_USER",
        "CASPER_SMTP_PASSWORD",
        "CASPER_SMTP_FROM",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GROQ_API_KEY=gsk_test",
                "CASPER_MIN_BRIGHTNESS=15",
                "CASPER_SMTP_HOST=smtp.gmail.com",
                "CASPER_SMTP_PORT=587",
                "CASPER_SMTP_USER=casper@example.com",
                "CASPER_SMTP_PASSWORD=secret",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.min_brightness == 15
    assert cfg.smtp_host == "smtp.gmail.com"
    assert cfg.smtp_port == 587
    assert cfg.smtp_user == "casper@example.com"
    assert cfg.smtp_from == "casper@example.com"

    env_file.write_text("GROQ_API_KEY=gsk_test\nCASPER_MIN_BRIGHTNESS=150\n", encoding="utf-8")
    try:
        with pytest.raises(ConfigError, match="CASPER_MIN_BRIGHTNESS"):
            load_config(env_path=env_file, override=True)
    finally:
        for key in (
            "GROQ_API_KEY",
            "CASPER_MIN_BRIGHTNESS",
            "CASPER_SMTP_HOST",
            "CASPER_SMTP_PORT",
            "CASPER_SMTP_USER",
            "CASPER_SMTP_PASSWORD",
            "CASPER_SMTP_FROM",
        ):
            os.environ.pop(key, None)


def test_set_volume_clamping_and_missing_pycaw() -> None:
    calls: list[tuple[int | None, bool | None]] = []

    def fake_pycaw(level: int | None, mute: bool | None) -> str:
        calls.append((level, mute))
        if level is None and mute is None:
            return "Current volume is 50% (unmuted)."
        return f"Volume={level}, mute={mute}"

    assert "50%" in set_volume(pycaw_handler=fake_pycaw)
    assert set_volume(level=140, mute=False, pycaw_handler=fake_pycaw) == "Volume=100, mute=False"
    assert set_volume(level=-10, mute=True, pycaw_handler=fake_pycaw) == "Volume=0, mute=True"
    assert calls == [(None, None), (100, False), (0, True)]

    def missing_pycaw(_l, _m):
        raise ImportError("No module named 'pycaw'")

    assert "pycaw" in set_volume(level=50, pycaw_handler=missing_pycaw)


def test_set_brightness_clamping_and_wmi_fallback() -> None:
    sbc_calls: list[int] = []

    class FakeSBC:
        def get_brightness(self, display=0):
            return [65]

        def set_brightness(self, val):
            sbc_calls.append(val)

    assert "65%" in set_brightness(sbc_module=FakeSBC())
    assert set_brightness(level=2, min_brightness=10, sbc_module=FakeSBC()) == "Screen brightness set to 10%."
    assert set_brightness(level=150, min_brightness=10, sbc_module=FakeSBC()) == "Screen brightness set to 100%."
    assert sbc_calls == [10, 100]

    # When sbc fails, falls back to PowerShell WMI
    ps_scripts: list[str] = []

    class FailingSBC:
        def get_brightness(self, display=0):
            raise RuntimeError("no sbc")

        def set_brightness(self, _val):
            raise RuntimeError("no sbc")

    def fake_ps(script: str) -> str:
        ps_scripts.append(script)
        return "72"

    assert "72%" in set_brightness(sbc_module=FailingSBC(), ps_runner=fake_ps)
    assert set_brightness(level=5, min_brightness=15, sbc_module=FailingSBC(), ps_runner=fake_ps) == "Screen brightness set to 15%."
    assert "WmiSetBrightness(1, 15)" in ps_scripts[-1]


def test_whatsapp_uri_and_send_message() -> None:
    uri, wa_url = build_whatsapp_send_uri("+20 100-123-4567", "Hello Casper!")
    assert uri == "whatsapp://send?phone=201001234567&text=Hello%20Casper%21"
    assert wa_url == "https://wa.me/201001234567?text=Hello%20Casper%21"

    opened: list[str] = []
    res = send_whatsapp_message("+20 100-123-4567", "Hi there!", uri_opener=opened.append)
    assert "Opened WhatsApp" in res
    assert opened == ["whatsapp://send?phone=201001234567&text=Hi%20there%21"]


def test_send_email_validation_missing_smtp_and_mocked_send() -> None:
    with pytest.raises(GuardrailError, match="Invalid email"):
        validate_email_address("not-an-email")

    missing_res = send_email(
        "friend@example.com",
        "Hello",
        "Body text",
        smtp_host="",
        smtp_user="",
        smtp_password="",
    )
    assert "CASPER_SMTP_HOST" in missing_res
    assert "CASPER_SMTP_USER" in missing_res
    assert "CASPER_SMTP_PASSWORD" in missing_res

    sent_messages: list[object] = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            assert host == "smtp.example.com"
            assert port == 587

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def starttls(self):
            pass

        def login(self, user, password):
            assert user == "casper@example.com"
            assert password == "secret"

        def send_message(self, msg):
            sent_messages.append(msg)

    ok_res = send_email(
        "friend@example.com",
        "Casper Update",
        "Meow! All good.",
        smtp_host="smtp.example.com",
        smtp_port=587,
        smtp_user="casper@example.com",
        smtp_password="secret",
        smtp_factory=FakeSMTP,
    )
    assert "Sent email to friend@example.com" in ok_res
    assert len(sent_messages) == 1


def test_registry_and_confirmation_flow_for_whatsapp_and_email(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test",
        smtp_host="smtp.example.com",
        smtp_user="casper@example.com",
        smtp_password="secret",
    )
    registry = build_default_registry(cfg)

    assert registry.get("set_volume").safety_level == SafetyLevel.DIRECT
    assert registry.get("set_brightness").safety_level == SafetyLevel.DIRECT
    assert registry.get("send_whatsapp_message").safety_level == SafetyLevel.CONFIRMATION_REQUIRED
    assert registry.get("send_email").safety_level == SafetyLevel.CONFIRMATION_REQUIRED

    wa_req = registry.inspect_call(
        "c1",
        "send_whatsapp_message",
        {"recipient": "+201001234567", "message": "On my way!"},
    )
    assert "+201001234567" in wa_req.summary
    assert "On my way!" in wa_req.summary

    email_req = registry.inspect_call(
        "c2",
        "send_email",
        {"to_address": "friend@example.com", "subject": "Hi", "body": "Checking in"},
    )
    assert "friend@example.com" in email_req.summary
    assert "Hi" in email_req.summary
    assert "Checking in" in email_req.summary

    # Verify GroqClient requires confirmation before executing send_whatsapp_message
    launched: list[str] = []
    monkeypatch.setattr(
        "app.tools.registry.send_whatsapp_message",
        lambda recipient, message, **_kwargs: launched.append(recipient) or f"Sent to {recipient}",
    )

    calls = [0]

    class FakeCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            calls[0] += 1
            if calls[0] == 1:
                tc = SimpleNamespace(
                    id="c_wa",
                    function=SimpleNamespace(
                        name="send_whatsapp_message",
                        arguments=json.dumps({"recipient": "+201001234567", "message": "Hi!"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="WhatsApp is ready!"))]
            )

    client = GroqClient(
        api_key="gsk_test",
        tool_registry=registry,
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    turn = client.generate_turn("Send WhatsApp to +201001234567 saying Hi!")
    assert turn.pending_confirmation is not None
    assert launched == []

    # Cancel in ChatWidget aborts without executing
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    widget = ChatWidget(ai_client=client)
    widget._handle_confirmation_needed(turn.pending_confirmation)
    assert widget.confirm_frame.isHidden() is False
    widget._on_cancel_clicked()
    assert launched == []

    # Confirm executes
    reply = client.execute_confirmed_tool(turn.pending_confirmation)
    assert launched == ["+201001234567"]
    assert reply == "WhatsApp is ready!"
    widget.close()
    assert app is not None
