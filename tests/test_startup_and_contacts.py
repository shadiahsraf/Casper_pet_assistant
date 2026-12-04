"""Unit tests for text-only default, wake up command, Windows autostart, and contacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.config import DEFAULT_ASSETS_DIR, AppConfig, load_config
from app.tools.guardrails import SafetyLevel
from app.tools.messaging_tools import lookup_contact, save_contact, send_whatsapp_message
from app.tools.registry import build_default_registry
from app.tools.startup_tool import STARTUP_SCRIPT_NAME, set_autostart
from app.ui.chat_widget import is_wake_up_command
from app.ui.pet_window import AvatarState, PetWindow


def test_text_only_default_tts_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CASPER_TTS_ENABLED", raising=False)
    monkeypatch.delenv("CASPER_CONTACTS_FILE", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.tts_enabled is False
    assert cfg.contacts_file.name == "contacts.json"


def test_wake_up_command_wakes_pet_without_calling_ai() -> None:
    assert is_wake_up_command("wake up") is True
    assert is_wake_up_command("WakeUp!") is True
    assert is_wake_up_command("اصحى") is True
    assert is_wake_up_command("hello casper") is False

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(groq_api_key="gsk_test", assets_dir=DEFAULT_ASSETS_DIR)
    win = PetWindow(cfg, GroqClient("gsk_test", client=object()))

    # Put Casper to sleep
    win.controller.set_state(AvatarState.SLEEPING)
    submitted_to_ai: list[str] = []
    win.chat_widget.message_submitted.connect(submitted_to_ai.append)

    win.chat_widget.input_box.setText("اصحى")
    win.chat_widget._on_send_clicked()

    assert win.controller.state == AvatarState.IDLE
    assert submitted_to_ai == []
    assert win._chat_visible is True
    assert "صاحي" in win.chat_widget.chat_log.toPlainText()

    win.close()
    assert app is not None


def test_windows_autostart_create_and_remove(tmp_path: Path) -> None:
    startup_dir = tmp_path / "Startup"
    fake_python = tmp_path / "python.exe"
    fake_python.write_text("", encoding="utf-8")

    enable_msg = set_autostart(
        True,
        startup_dir=startup_dir,
        project_root=tmp_path,
        python_exe=str(fake_python),
    )
    script = startup_dir / STARTUP_SCRIPT_NAME
    assert "Added Casper to Windows Startup" in enable_msg
    assert script.exists()
    content = script.read_text(encoding="utf-8")
    assert "-m app.main" in content

    disable_msg = set_autostart(False, startup_dir=startup_dir)
    assert "Removed Casper from Windows Startup" in disable_msg
    assert not script.exists()


def test_contacts_save_lookup_and_whatsapp_resolution(tmp_path: Path) -> None:
    contacts_file = tmp_path / "data" / "contacts.json"

    save_msg = save_contact("أخويا", "Ahmed", "+201001234567", contacts_file)
    assert "Ahmed" in save_msg

    # Exact alias match (Arabic) and fuzzy/case-insensitive name match
    assert len(lookup_contact("أخويا", contacts_file)) == 1
    assert lookup_contact("ahmed", contacts_file)[0]["phone"] == "+201001234567"
    assert lookup_contact("Ahmde", contacts_file)[0]["name"] == "Ahmed"

    # Resolve alias in send_whatsapp_message
    opened_uris: list[str] = []
    res = send_whatsapp_message(
        "أخويا",
        "عامل ايه؟",
        contacts_file=contacts_file,
        uri_opener=opened_uris.append,
    )
    assert "Ahmed" in res
    assert len(opened_uris) == 1
    assert opened_uris[0].startswith("whatsapp://send?phone=201001234567&text=")

    # Unknown contact asks user for phone number instead of failing silently
    unknown_res = send_whatsapp_message(
        "cousin",
        "Hey!",
        contacts_file=contacts_file,
        uri_opener=opened_uris.append,
    )
    assert "phone number" in unknown_res.lower()
    assert len(opened_uris) == 1


def test_whatsapp_contact_confirmation_flow_with_groq(tmp_path: Path) -> None:
    contacts_file = tmp_path / "contacts.json"
    save_contact("brother", "Omar", "+201112223334", contacts_file)

    cfg = AppConfig(groq_api_key="gsk_test", contacts_file=contacts_file)
    registry = build_default_registry(cfg)
    assert registry.get("lookup_contact").safety_level == SafetyLevel.DIRECT
    assert registry.get("save_contact").safety_level == SafetyLevel.CONFIRMATION_REQUIRED
    assert registry.get("set_autostart").safety_level == SafetyLevel.CONFIRMATION_REQUIRED

    calls = [0]

    class FakeCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            calls[0] += 1
            if calls[0] == 1:
                tc = SimpleNamespace(
                    id="c_wa_alias",
                    function=SimpleNamespace(
                        name="send_whatsapp_message",
                        arguments=json.dumps({"recipient": "brother", "message": "Call me"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Sent to Omar!"))]
            )

    client = GroqClient(
        api_key="gsk_test",
        tool_registry=registry,
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    turn = client.generate_turn("Send WhatsApp to my brother saying Call me")
    assert turn.pending_confirmation is not None
    assert turn.pending_confirmation.tool_request.name == "send_whatsapp_message"
