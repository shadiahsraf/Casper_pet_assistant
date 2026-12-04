"""Unit tests for Iteration 3 safe tools, guardrails, WhatsApp allowlist, and confirmation UI."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.config import DEFAULT_ALLOWED_APPS, AppConfig, load_config
from app.tools.builtin_tools import add_note, get_pet_status, list_notes, open_app, open_url
from app.tools.guardrails import GuardrailError, SafetyLevel, validate_allowed_app, validate_http_url
from app.tools.registry import build_default_registry
from app.ui.chat_widget import ChatWidget


def test_allowed_apps_and_notes_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("GROQ_API_KEY", "CASPER_ALLOWED_APPS", "CASPER_NOTES_FILE"):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.allowed_apps == DEFAULT_ALLOWED_APPS
    assert "whatsapp" in cfg.allowed_apps
    assert cfg.notes_file.name == "casper_notes.json"

    env_file.write_text(
        "GROQ_API_KEY=gsk_test_123\nCASPER_ALLOWED_APPS= WhatsApp , Notepad , whatsapp \n",
        encoding="utf-8",
    )
    cfg_custom = load_config(env_path=env_file, override=True)
    assert cfg_custom.allowed_apps == ("whatsapp", "notepad")


def test_guardrails_reject_disallowed_apps_and_urls() -> None:
    assert validate_allowed_app("WhatsApp", DEFAULT_ALLOWED_APPS) == "whatsapp"

    for bad_app in ("powershell", "cmd", "bash", ""):
        with pytest.raises(GuardrailError):
            validate_allowed_app(bad_app, DEFAULT_ALLOWED_APPS)

    assert validate_http_url("https://example.com/docs") == "https://example.com/docs"
    for bad_url in ("file:///C:/Windows/System32", "javascript:alert(1)", "ftp://example.com", ""):
        with pytest.raises(GuardrailError):
            validate_http_url(bad_url)


def test_open_app_whatsapp_and_not_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "nonexistent_localappdata"))
    launched_uris: list[str] = []

    res = open_app(
        "whatsapp",
        DEFAULT_ALLOWED_APPS,
        which_fn=lambda _name: None,
        uri_opener=launched_uris.append,
    )
    assert res == "Opened WhatsApp."
    assert launched_uris == ["whatsapp://"]

    def failing_uri(_uri: str) -> None:
        raise OSError("No handler")

    res_missing = open_app(
        "whatsapp",
        DEFAULT_ALLOWED_APPS,
        which_fn=lambda _name: None,
        uri_opener=failing_uri,
    )
    assert "does not appear to be installed" in res_missing


def test_get_pet_status_open_url_and_notes_persistence(tmp_path: Path) -> None:
    fixed_now = datetime(2026, 11, 24, 22, 35, 0)
    status = get_pet_status(energy=77, state="idle", now_fn=lambda: fixed_now)
    assert status == {
        "energy": 77,
        "state": "idle",
        "local_time": "2026-11-24 22:35:00",
    }

    opened_urls: list[str] = []
    assert "Opened https://groq.com" in open_url(
        "https://groq.com",
        opener=lambda u: opened_urls.append(u) or True,
    )
    assert opened_urls == ["https://groq.com"]

    notes_file = tmp_path / "data" / "casper_notes.json"
    assert list_notes(notes_file) == []
    saved = add_note("Buy dry food", notes_file, now_fn=lambda: fixed_now)
    assert "Buy dry food" in saved
    notes = list_notes(notes_file)
    assert len(notes) == 1
    assert notes[0]["text"] == "Buy dry food"
    assert notes[0]["created_at"] == "2026-11-24 22:35:00"


def test_groq_client_direct_and_confirmation_tool_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test",
        notes_file=tmp_path / "notes.json",
    )
    registry = build_default_registry(
        cfg,
        status_provider=lambda: {"energy": 90, "state": "idle", "local_time": "2026-11-24 22:35:00"},
    )

    # 1. Direct tool: get_pet_status
    call_count = [0]

    class FakeDirectCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                tc = SimpleNamespace(
                    id="call_status",
                    function=SimpleNamespace(name="get_pet_status", arguments="{}"),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            assert any(m.get("role") == "tool" and "90" in m.get("content", "") for m in messages)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Energy is 90%!"))]
            )

    direct_client = GroqClient(
        api_key="gsk_test",
        tool_registry=registry,
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeDirectCompletions())),
    )
    turn = direct_client.generate_turn("How is your energy?", energy=90)
    assert turn.pending_confirmation is None
    assert turn.reply_text == "Energy is 90%!"

    # 2. Confirmation-required tool: open_app("whatsapp")
    launched: list[str] = []
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "no_localappdata"))
    monkeypatch.setattr(
        "app.tools.registry.open_app",
        lambda app_name, allowed: launched.append(app_name) or f"Opened {app_name}.",
    )

    confirm_calls = [0]

    class FakeConfirmCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            confirm_calls[0] += 1
            if confirm_calls[0] == 1:
                tc = SimpleNamespace(
                    id="call_wa",
                    function=SimpleNamespace(
                        name="open_app",
                        arguments=json.dumps({"app_name": "whatsapp"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Opened WhatsApp for you!"))]
            )

    confirm_client = GroqClient(
        api_key="gsk_test",
        tool_registry=registry,
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeConfirmCompletions())),
    )
    turn_pending = confirm_client.generate_turn("Open WhatsApp", energy=90)
    assert turn_pending.reply_text is None
    assert turn_pending.pending_confirmation is not None
    assert turn_pending.pending_confirmation.tool_request.safety_level == SafetyLevel.CONFIRMATION_REQUIRED
    assert launched == []  # Not executed before user confirms!

    final_reply = confirm_client.execute_confirmed_tool(turn_pending.pending_confirmation)
    assert launched == ["whatsapp"]
    assert final_reply == "Opened WhatsApp for you!"


def test_chat_widget_confirmation_cancel_flow() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    widget = ChatWidget(ai_client=GroqClient("gsk_test", client=object()))

    cancelled_events: list[bool] = []
    widget.confirmation_cancelled.connect(lambda: cancelled_events.append(True))

    pending = SimpleNamespace(
        tool_request=SimpleNamespace(summary="Open app 'whatsapp'?")
    )
    widget._handle_confirmation_needed(pending)  # type: ignore[arg-type]
    assert widget.confirm_frame.isHidden() is False
    assert "whatsapp" in widget.confirm_label.text()

    widget._on_cancel_clicked()
    assert widget.confirm_frame.isHidden() is True
    assert cancelled_events == [True]
    assert "cancelled" in widget.chat_log.toPlainText().lower()

    widget.close()
    assert app is not None
